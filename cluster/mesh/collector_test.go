package main

import (
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

const podList = `{"items":[
 {"metadata":{"name":"auth-1","labels":{"service":"auth"}},"status":{"phase":"Running","podIP":"10.0.0.1",
  "conditions":[{"type":"Ready","status":"True"}],"containerStatuses":[{"restartCount":0}]}},
 {"metadata":{"name":"auth-2","labels":{"service":"auth"}},"status":{"phase":"Pending",
  "conditions":[{"type":"Ready","status":"False"}]}},
 {"metadata":{"name":"auth-3","deletionTimestamp":"2026-12-28T00:00:00Z","labels":{"service":"auth"}},
  "status":{"phase":"Running","podIP":"10.0.0.3","conditions":[{"type":"Ready","status":"True"}],
  "containerStatuses":[{"restartCount":2}]}},
 {"metadata":{"name":"auth-4","deletionTimestamp":"2026-12-28T00:00:00Z","labels":{"service":"auth"}},
  "status":{"phase":"Succeeded","podIP":"10.0.0.4"}},
 {"metadata":{"name":"sender-1","labels":{"role":"sender"}},"status":{"phase":"Running","podIP":"10.0.0.9"}}]}`

func TestPodsAreReadFromTheListOfKubernetes(t *testing.T) {
	t.Parallel()
	pods, restarts, err := parsePods(strings.NewReader(podList))
	if err != nil || restarts != 2 || len(pods) != 3 {
		t.Fatalf("%v, %d restarts, %d pods", err, restarts, len(pods))
	}
	if !pods[0].ready || pods[0].stopping || pods[0].address != "10.0.0.1:8081" {
		t.Errorf("first pod %+v", pods[0])
	}
	if pods[1].ready || pods[1].address != "" {
		t.Errorf("a pod that is not scheduled yet: %+v", pods[1])
	}
	if pods[2].ready || !pods[2].stopping {
		t.Errorf("a stopping pod is not ready: %+v", pods[2])
	}
	got := count(pods)["auth"]
	if got != (counts{Ready: 1, Pending: 1, Terminating: 1}) {
		t.Errorf("counts %+v", got)
	}
}

func address(url string) string { return strings.TrimPrefix(url, "http://") }

func TestTheCollectorAddsUpPodsAndRecoversLateNumbers(t *testing.T) {
	t.Parallel()
	s := plain("auth", 100)
	s.Kappa = 1
	first, workOne, one := start(t, s, nil)
	_, workTwo, two := start(t, s, nil)
	database, _, three := start(t, plain("database", 0.5), nil)
	broken := httptest.NewServer(http.NotFoundHandler())
	defer broken.Close()

	second := address(broken.URL) // the second pod cannot be read at first
	c := newCollector(func() ([]podState, int, error) {
		return []podState{{name: "auth-1", service: "auth", address: address(one), ready: true},
			{name: "auth-2", service: "auth", address: second, ready: true},
			{name: "auth-3", service: "auth", address: "127.0.0.1:1"}, // starting, not listening yet
			{name: "database-1", service: "database", address: address(three), ready: true}}, 0, nil
	}, address(three))
	untilNextSecond()
	c.step(time.Now().Unix())
	call := newCaller("sender", map[string]string{"one": workOne, "two": workTwo}, 0)
	for i := uint64(0); i < 10; i++ {
		call.send("one", i, false, true)
		call.send("two", i, i%2 == 0, true)
	}
	database.mu.Lock()
	for i := 0; i < 2250; i++ {
		database.queue = append(database.queue, &waiting{time.Now(), time.Now().Unix() + 5, make(chan time.Time, 1)})
	}
	database.mu.Unlock()
	busy := time.Now().Unix()
	untilNextSecond()
	c.step(time.Now().Unix())

	auth := c.rows[busy].Services["auth"]
	if auth.New != 10 || auth.Retry != 0 || auth.Ready != 2 || auth.Pending != 1 || c.rows[busy].Missing != 1 {
		t.Errorf("before the second pod answers: %+v, missing %d", auth, c.rows[busy].Missing)
	}
	if queue := c.rows[busy+1].DatabaseQueue; queue != 2250 {
		t.Errorf("database queue %d at the start of the next second", queue)
	}
	if got := first.speed(); math.Abs(got-100/1.25) > 1e-9 {
		t.Errorf("speed %.2f with a database queue at 75%%, want 80", got)
	}
	first.mu.Lock()
	if first.limit != 50000 {
		t.Errorf("limit %d with two ready pods", first.limit)
	}
	first.mu.Unlock()

	second = address(two)
	untilNextSecond()
	c.step(time.Now().Unix())
	if auth.New != 15 || auth.Retry != 5 || auth.Done != 20 || c.rows[busy].Missing != 0 {
		t.Errorf("after it answers: %+v, missing %d", auth, c.rows[busy].Missing)
	}
	if n := len(c.pods["auth-2"].rows); n == 0 {
		t.Error("the record per pod is empty")
	}
}

func TestTheCollectorForgetsAfterTwoHours(t *testing.T) {
	t.Parallel()
	first := []podState{{name: "old", service: "order", ready: true}, {name: "stays", service: "order", ready: true}}
	pods := first
	c := newCollector(func() ([]podState, int, error) { return pods, 0, nil }, "127.0.0.1:1")
	const begin = 1000000
	for second := int64(begin); second < begin+3*keepSeconds; second += 60 {
		if second > begin+60 {
			pods = first[1:]
		}
		c.step(second)
		c.mu.Lock()
		for _, pod := range pods {
			c.merge(c.pods[pod.name], []row{{Second: second - 1, New: 1}})
		}
		c.mu.Unlock()
	}
	if c.pods["old"] != nil || c.pods["stays"] == nil {
		t.Errorf("pods kept: %d", len(c.pods))
	}
	if n := len(c.pods["stays"].rows); n < keepSeconds/60 || n > keepSeconds/60+2 {
		t.Errorf("%d rows kept for one pod, want %d", n, keepSeconds/60)
	}
}

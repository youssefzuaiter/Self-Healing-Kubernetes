package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func plain(name string, rate float64) settings {
	return settings{Name: name, Rate: rate, Base: time.Millisecond, Queue: 100000, Window: 5, Retry: 0.5,
		DatabaseQueue: 3000, Threshold: 0.5}
}

// start runs a pod and returns the address of its work port and the URL of its control port.
func start(t *testing.T, s settings, urls map[string]string) (*pod, string, string) {
	t.Helper()
	p := newPod(s, urls)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	control := httptest.NewServer(p.control())
	go p.serveWork(listener)
	p.run()
	t.Cleanup(func() { listener.Close(); control.Close() })
	return p, listener.Addr().String(), control.URL
}

func read(t *testing.T, url string) podRows {
	t.Helper()
	response, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	var out podRows
	if err := json.NewDecoder(response.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	return out
}

func untilNextSecond() {
	time.Sleep(time.Until(time.Now().Truncate(time.Second).Add(time.Second + 20*time.Millisecond)))
}

func TestAPodKeepsItsSetSpeed(t *testing.T) {
	t.Parallel()
	_, work, control := start(t, plain("order", 200), nil)
	untilNextSecond()
	c := newCaller("sender", map[string]string{"order": work}, 0.5)
	for i := 0; i < 700; i++ {
		go c.send("order", uint64(i), false, true)
	}
	time.Sleep(3200 * time.Millisecond)
	rows := read(t, control+"/rows?after=0").Rows
	last := rows[len(rows)-2:]
	for _, row := range last {
		if math.Abs(float64(row.Done)-200) > 4 {
			t.Errorf("completed %d in one second, want 200", row.Done)
		}
	}
	if wait := last[1].Wait / float64(last[1].Done); wait < 2 || wait > 3.1 {
		t.Errorf("average wait %.2f s in the third second, want about 2.5", wait)
	}
}

func TestWorkIsDroppedAtTheEndOfItsFifthSecond(t *testing.T) {
	t.Parallel()
	_, work, control := start(t, plain("order", 1), nil)
	untilNextSecond()
	begin := time.Now()
	c := newCaller("sender", map[string]string{"order": work}, 0.5)
	var ok, dropped atomic.Int64
	var group sync.WaitGroup
	for i := 0; i < 12; i++ {
		group.Add(1)
		go func() {
			defer group.Done()
			switch c.send("order", uint64(i), false, true) {
			case http.StatusOK:
				ok.Add(1)
			case http.StatusGatewayTimeout:
				dropped.Add(1)
				if waited := time.Since(begin).Seconds(); waited < 4.8 || waited > 5.2 {
					t.Errorf("dropped after %.2f s, want about 4.98", waited)
				}
			}
		}()
	}
	group.Wait()
	if ok.Load() != 5 || dropped.Load() != 7 {
		t.Errorf("%d served and %d dropped, want 5 and 7", ok.Load(), dropped.Load())
	}
	untilNextSecond()
	var timeouts, queue int64
	for _, row := range read(t, control+"/rows?after=0").Rows {
		timeouts += row.Timeout
		queue = row.Queue
	}
	if timeouts != 7 || queue != 0 {
		t.Errorf("recorded %d timeouts and a last queue of %d", timeouts, queue)
	}
}

func TestAFullQueueRefusesAndIsSharedByThePods(t *testing.T) {
	t.Parallel()
	s := plain("order", 0.5)
	s.Queue = 6
	_, work, control := start(t, s, nil)
	read(t, control+"/rows?after=0&pods=2") // two ready pods: three places each
	c := newCaller("sender", map[string]string{"order": work}, 0.5)
	untilNextSecond()
	var refused atomic.Int64
	for i := 0; i < 6; i++ {
		go func() {
			if c.send("order", uint64(i), false, true) == http.StatusServiceUnavailable {
				refused.Add(1)
			}
		}()
		time.Sleep(10 * time.Millisecond) // the first starts at once and leaves the queue
	}
	time.Sleep(100 * time.Millisecond)
	if refused.Load() != 2 {
		t.Errorf("%d refused, want 2", refused.Load())
	}
}

func TestLateTimersAreRecorded(t *testing.T) {
	t.Parallel()
	p := newPod(plain("order", 50), nil)
	p.timer(9*time.Millisecond, 100)
	p.timer(11*time.Millisecond, 100)
	if row := p.tally(100); row.Timers != 2 || row.Late != 1 {
		t.Errorf("recorded %d timers and %d late ones", row.Timers, row.Late)
	}
}

func TestAFullDatabaseSlowsTheOthers(t *testing.T) {
	t.Parallel()
	s := plain("order", 50)
	s.Kappa = 2.5
	p, _, control := start(t, s, nil)
	for queue, want := range map[int]float64{0: 1, 1500: 1, 2250: 1 / 1.625, 3000: 1 / 2.25} {
		read(t, fmt.Sprintf("%s/rows?after=0&queue=%d", control, queue))
		if got := p.speed(); math.Abs(got-50*want) > 1e-9 {
			t.Errorf("speed %.3f at a database queue of %d, want %.3f", got, queue, 50*want)
		}
	}
}

func TestCallsFollowTheirShares(t *testing.T) {
	t.Parallel()
	const n = 100000
	count := map[string]int{}
	for id := uint64(0); id < n; id++ {
		both := 0
		for _, to := range chosen("gateway", []share{{"auth", 1}, {"catalog", 0.8}, {"order", 0.2}}, id) {
			count[to]++
			if to != "auth" {
				both++
			}
		}
		if both != 1 {
			t.Fatalf("request %d goes to %d of Catalog and Order", id, both)
		}
		for from, share1 := range map[string]float64{"auth": 0.3, "catalog": 0.5, "order": 1} {
			count[from+">database"] += len(chosen(from, []share{{"database", share1}}, id))
		}
	}
	for name, want := range map[string]float64{"auth": 1, "catalog": 0.8, "order": 0.2, "auth>database": 0.3,
		"catalog>database": 0.5, "order>database": 1} {
		if got := float64(count[name]) / n; math.Abs(got-want) > 0.005 {
			t.Errorf("%s: share %.4f, want %.4f", name, got, want)
		}
	}
}

func TestHalfOfTheDroppedCallsAreSentAgain(t *testing.T) {
	t.Parallel()
	_, work, control := start(t, plain("database", 0.1), nil)
	c := newCaller("order", map[string]string{"database": work}, 0.5)
	untilNextSecond()
	for i := 0; i < 600; i++ {
		go c.call("database", uint64(i), true)
	}
	time.Sleep(5500 * time.Millisecond)
	untilNextSecond()
	var timeouts, retries, first int64
	for _, row := range read(t, control+"/rows?after=0").Rows {
		timeouts, retries, first = timeouts+row.Timeout, retries+row.Retry, first+row.New
	}
	if first != 600 || timeouts < 598 || math.Abs(float64(retries)/float64(timeouts)-0.5) > 0.07 {
		t.Errorf("%d first calls, %d timeouts, %d sent again", first, timeouts, retries)
	}
}

type counting struct {
	net.Listener
	opened atomic.Int64
}

func (c *counting) Accept() (net.Conn, error) {
	conn, err := c.Listener.Accept()
	if err == nil {
		c.opened.Add(1)
	}
	return conn, err
}

func TestConnectionsCloseAfterOneSecond(t *testing.T) {
	t.Parallel()
	p := newPod(plain("order", 1000), nil)
	inner, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	listener := &counting{Listener: inner}
	defer inner.Close()
	go p.serveWork(listener)
	p.run()
	c := newCaller("sender", map[string]string{"order": inner.Addr().String()}, 0.5)
	for begin := time.Now(); time.Since(begin) < 2500*time.Millisecond; {
		if status := c.send("order", 1, false, true); status != http.StatusOK {
			t.Fatalf("status %d", status)
		}
		time.Sleep(5 * time.Millisecond)
	}
	if n := listener.opened.Load(); n != 3 {
		t.Errorf("%d connections in 2.5 s, want 3", n)
	}
	time.Sleep(1100 * time.Millisecond) // an idle connection is not used again after a second
	if c.send("order", 1, false, true) != http.StatusOK || listener.opened.Load() != 4 {
		t.Errorf("%d connections after a pause, want 4", listener.opened.Load())
	}
}

func TestASoloRequestMakesNoCalls(t *testing.T) {
	t.Parallel()
	s := plain("order", 1000)
	s.Calls = []share{{"database", 1}}
	_, work, _ := start(t, s, map[string]string{"database": "127.0.0.1:1"}) // nobody answers there
	c := newCaller("sender", map[string]string{"order": work}, 0.5)
	if solo, whole := c.send("order", 1, false, true), c.send("order", 1, false, false); solo != http.StatusOK ||
		whole != http.StatusBadGateway {
		t.Errorf("a solo request ended with %d, a whole one with %d", solo, whole)
	}
}

func TestAConnectionClosedByTheOtherSideIsReplaced(t *testing.T) {
	t.Parallel()
	p, work, _ := start(t, plain("order", 1000), nil)
	c := newCaller("sender", map[string]string{"order": work}, 0.5)
	c.send("order", 1, false, true)
	c.idle["order"][0].Conn.(*net.TCPConn).CloseWrite() // the pod sees the end and closes its side
	time.Sleep(50 * time.Millisecond)
	if status := c.send("order", 2, false, true); status != http.StatusOK {
		t.Errorf("status %d", status)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	var done int64
	for _, row := range p.rows {
		done += row.Done
	}
	if done != 2 {
		t.Errorf("%d requests served, want 2", done)
	}
}

func TestTheWholeApplication(t *testing.T) {
	t.Parallel()
	urls := map[string]string{}
	calls := map[string][]share{"gateway": {{"auth", 1}, {"catalog", 0.8}, {"order", 0.2}},
		"auth": {{"database", 0.3}}, "catalog": {{"database", 0.5}}, "order": {{"database", 1}}}
	controls := map[string]string{}
	for _, name := range []string{"database", "order", "catalog", "auth", "gateway"} {
		s := plain(name, 1000)
		s.Base, s.Calls = 5*time.Millisecond, calls[name]
		_, urls[name], controls[name] = start(t, s, urls)
	}
	run := newRun([]uint32{}, 7)
	for i := uint32(0); i < 400; i++ {
		run.planned = append(run.planned, i*5000) // 200 requests/s for two seconds
	}
	run.prepare()
	untilNextSecond()
	run.play(newCaller("sender", map[string]string{"gateway": urls["gateway"]}, 0.5), "gateway", false,
		time.Now().Add(100*time.Millisecond))
	want := map[string]int64{"gateway": 400}
	for i := range run.planned {
		if run.status[i] != statusOK {
			t.Fatalf("request %d ended with %d", i, run.status[i])
		}
		id := run.id(i)
		for _, to := range chosen("gateway", calls["gateway"], id) {
			want[to]++
			want["database"] += int64(len(chosen(to, calls[to], id)))
		}
		if run.latency[i] < 15000 || run.latency[i] > 400000 {
			t.Errorf("request %d took %d us", i, run.latency[i])
		}
	}
	untilNextSecond()
	for name, control := range controls {
		var got int64
		for _, row := range read(t, control+"/rows?after=0").Rows {
			got += row.New
		}
		if got != want[name] {
			t.Errorf("%s got %d calls, want %d", name, got, want[name])
		}
	}
}

func TestAStoppingPodStillAnswersAndIsNotReady(t *testing.T) {
	t.Parallel()
	p, work, control := start(t, plain("order", 100), nil)
	status := func(path string) (int, bool) { // Go's own client, to show that this is ordinary HTTP
		url := control + path
		if path == "/" {
			url = "http://" + work + "/"
		}
		response, err := http.Get(url)
		if err != nil {
			t.Fatal(err)
		}
		defer response.Body.Close()
		io.Copy(io.Discard, response.Body)
		return response.StatusCode, response.Close
	}
	if code, _ := status("/ready"); code != http.StatusServiceUnavailable {
		t.Errorf("a starting pod answers /ready with %d", code)
	}
	p.ready.Store(true)
	if code, closes := status("/"); code != http.StatusOK || closes {
		t.Errorf("a ready pod answers %d, closes %v", code, closes)
	}
	p.stopping.Store(true)
	if code, _ := status("/ready"); code != http.StatusServiceUnavailable {
		t.Errorf("a stopping pod answers /ready with %d", code)
	}
	if code, closes := status("/"); code != http.StatusOK || !closes {
		t.Errorf("a stopping pod answers %d, closes %v", code, closes)
	}
}

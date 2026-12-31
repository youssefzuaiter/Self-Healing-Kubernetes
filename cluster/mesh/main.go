// Stand-in services, traffic sender and collector for the cluster test (PLAN_CLUSTER.md).
//
// One program with three roles and no dependency outside the standard library:
//
//	mesh service    one pod of Gateway, Auth, Catalog, Order or Database
//	mesh sender     plays a list of request times and records what happened to each request
//	mesh collector  reads every pod once a second and keeps the record per second
//
// A service pod starts one request every 1/speed seconds, in order of arrival. Each request then
// takes the service's base latency, and only after that come the calls to other services. A waiting
// request is dropped at the end of its fifth clock second, as in the simulator (SPEC_01 Section 12).
// All waiting is done by timers, so a pod needs little processor time.
//
// Up to ten thousand requests can be open at once. Go's own HTTP code needs about 100 KB for each open
// connection, more than this Mac can spare, so the requests between services use the few lines of
// HTTP/1.1 in "send" and "serveWork". Everything else uses net/http.
package main

import (
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	lateLimit      = 10 * time.Millisecond // a timer that fires later than this counts as late
	connectionLife = time.Second
	workPort       = ":8080"
	controlPort    = ":8081" // readiness and counters
	headLimit      = 512     // bytes of a request or an answer; both are far shorter
)

// ------------------------------------------------------------------------------ settings

type share struct {
	To    string
	Share float64
}

type settings struct {
	Name          string
	Rate          float64 // requests/s of one pod
	Base          time.Duration
	Queue         int // of the whole service, shared equally by its ready pods
	Kappa         float64
	Window        int64 // clock seconds a request may wait
	Retry         float64
	Calls         []share
	DatabaseQueue float64
	Threshold     float64
	Boot, Stop    time.Duration
}

func env(name string) string {
	value := os.Getenv(name)
	if value == "" {
		log.Fatalf("%s is not set", name)
	}
	return value
}

func number(name string) float64 {
	value, err := strconv.ParseFloat(env(name), 64)
	if err != nil {
		log.Fatalf("%s: %v", name, err)
	}
	return value
}

func seconds(value float64) time.Duration { return time.Duration(value * float64(time.Second)) }

// parsePairs reads "auth=1 catalog=0.8" in order.
func parsePairs(text string) []share {
	var out []share
	for _, field := range strings.Fields(text) {
		name, value, _ := strings.Cut(field, "=")
		number, err := strconv.ParseFloat(value, 64)
		if err != nil {
			log.Fatalf("cannot read %q", field)
		}
		out = append(out, share{name, number})
	}
	return out
}

// ------------------------------------------------------------------------------ choices

// draw gives a number in [0, 1) that depends only on the request and the decision, so every
// controller meets the same requests making the same calls.
func draw(id uint64, decision string) float64 {
	h := fnv.New64a()
	var raw [8]byte
	binary.LittleEndian.PutUint64(raw[:], id)
	h.Write(raw[:])
	h.Write([]byte(decision))
	x := h.Sum64()
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x ^= x >> 31
	return float64(x>>11) / (1 << 53)
}

// chosen lists the services that this request calls, in order. One draw is laid over the shares end
// to end, so shares 1, 0.8 and 0.2 mean: always the first, then exactly one of the other two.
func chosen(from string, calls []share, id uint64) []string {
	var out []string
	u, low := draw(id, from), 0.0
	for _, call := range calls {
		position := u - low
		position -= math.Floor(position)
		if position < call.Share-1e-12 {
			out = append(out, call.To)
		}
		low += call.Share
	}
	return out
}

// ------------------------------------------------------------------------------ calls

// wire is one open connection. It carries one request at a time.
type wire struct {
	net.Conn
	idle time.Time
	head [headLimit]byte
}

// next reads up to the end of a header block and returns it. No message here has a body.
func (w *wire) next() ([]byte, error) {
	for n := 0; n < headLimit; {
		m, err := w.Read(w.head[n:])
		n += m
		if bytes.HasSuffix(w.head[:n], []byte("\r\n\r\n")) {
			return w.head[:n], nil
		}
		if err != nil {
			return nil, err
		}
	}
	return nil, fmt.Errorf("a message of over %d bytes", headLimit)
}

type caller struct {
	name  string
	urls  map[string]string // host:port of each service
	retry float64
	mu    sync.Mutex
	idle  map[string][]*wire
}

func newCaller(name string, urls map[string]string, retry float64) *caller {
	return &caller{name: name, urls: urls, retry: retry, idle: map[string][]*wire{}}
}

// open takes the connection that was used last, or makes a new one. Kubernetes picks the pod.
func (c *caller) open(to string, fresh bool) (w *wire, reused bool, err error) {
	c.mu.Lock()
	list := c.idle[to] // oldest first
	expired := 0
	for expired < len(list) && time.Since(list[expired].idle) >= connectionLife {
		list[expired].Close()
		list[expired] = nil
		expired++
	}
	list = list[expired:]
	if !fresh && len(list) > 0 {
		w, list = list[len(list)-1], list[:len(list)-1]
	}
	c.idle[to] = list
	c.mu.Unlock()
	if w != nil {
		return w, true, nil
	}
	conn, err := net.DialTimeout("tcp", c.urls[to], 5*time.Second)
	if err != nil {
		return nil, false, err
	}
	return &wire{Conn: conn}, false, nil
}

// send makes one call. It returns the status, or 0 if the connection broke. A connection that the
// other side had already closed while idle is replaced once, as HTTP allows.
func (c *caller) send(to string, id uint64, again, solo bool) int {
	message := append(make([]byte, 0, 128), "GET / HTTP/1.1\r\nHost: "...)
	message = append(append(message, to...), "\r\nX-Id: "...)
	message = strconv.AppendUint(message, id, 10)
	if again {
		message = append(message, "\r\nX-Retry: 1"...)
	}
	if solo {
		message = append(message, "\r\nX-Solo: 1"...)
	}
	message = append(message, "\r\n\r\n"...)
	for fresh := false; ; fresh = true {
		w, reused, err := c.open(to, fresh)
		if err != nil {
			return 0
		}
		var head []byte
		if _, err = w.Write(message); err == nil {
			head, err = w.next()
		}
		if err != nil {
			w.Close()
			if reused {
				continue
			}
			return 0
		}
		status := 0
		if len(head) > 12 {
			status, _ = strconv.Atoi(string(head[9:12]))
		}
		if bytes.Contains(head, []byte("Connection: close")) {
			w.Close()
		} else {
			w.idle = time.Now()
			c.mu.Lock()
			c.idle[to] = append(c.idle[to], w)
			c.mu.Unlock()
		}
		return status
	}
}

// call sends again, with the set probability, whenever the call was dropped from a queue.
func (c *caller) call(to string, id uint64, solo bool) int {
	for try := 0; ; try++ {
		status := c.send(to, id, try > 0, solo)
		if status != http.StatusGatewayTimeout || draw(id, fmt.Sprint(c.name, ">", to, "#", try)) >= c.retry {
			return status
		}
	}
}

// ------------------------------------------------------------------------------ service

type row struct {
	Second   int64
	New      int64
	Retry    int64
	Done     int64
	Overflow int64
	Timeout  int64
	Wait     float64 // seconds waited by the requests that were started
	Queue    int64   // waiting at the end of the second
	Timers   int64
	Late     int64
}

type podRows struct {
	Service string
	Closed  int64
	Rows    []row
}

type waiting struct {
	arrived time.Time
	expires int64
	started chan time.Time // the planned start, or zero if the request was dropped
}

type pod struct {
	settings
	caller   *caller
	ready    atomic.Bool
	stopping atomic.Bool

	mu     sync.Mutex
	wake   chan struct{}
	queue  []*waiting
	limit  int
	slow   float64
	rows   map[int64]*row
	closed int64
}

func newPod(s settings, urls map[string]string) *pod {
	return &pod{settings: s, caller: newCaller(s.Name, urls, s.Retry), wake: make(chan struct{}, 1),
		limit: s.Queue, slow: 1, rows: map[int64]*row{}}
}

func (p *pod) run() {
	go p.serve()
	go p.tick()
}

// tally returns the record of one second. The caller holds the lock.
func (p *pod) tally(second int64) *row {
	if p.rows[second] == nil {
		p.rows[second] = &row{Second: second}
	}
	return p.rows[second]
}

func (p *pod) timer(late time.Duration, second int64) {
	t := p.tally(second)
	t.Timers++
	if late > lateLimit {
		t.Late++
	}
}

func (p *pod) speed() float64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.Rate * p.slow
}

// serve starts waiting requests one by one. Planned starts, not actual ones, set the pace, so a late
// timer does not lower the speed.
func (p *pod) serve() {
	var next time.Time
	for {
		p.mu.Lock()
		if len(p.queue) == 0 {
			p.mu.Unlock()
			<-p.wake
			continue
		}
		head := p.queue[0]
		p.mu.Unlock()
		begin := head.arrived
		if next.After(begin) {
			begin = next
		}
		time.Sleep(time.Until(begin))

		p.mu.Lock()
		if len(p.queue) == 0 || p.queue[0] != head { // dropped while the timer ran
			p.mu.Unlock()
			continue
		}
		p.queue[0] = nil
		p.queue = p.queue[1:]
		now := time.Now()
		t := p.tally(now.Unix())
		t.Done++
		t.Wait += now.Sub(head.arrived).Seconds()
		p.timer(now.Sub(begin), now.Unix())
		next = begin.Add(seconds(1 / (p.Rate * p.slow)))
		p.mu.Unlock()
		head.started <- begin
	}
}

// tick closes every clock second: first drop what has waited too long, then note the queue.
func (p *pod) tick() {
	for {
		boundary := time.Now().Truncate(time.Second).Add(time.Second)
		for wait := time.Until(boundary); wait > 0; wait = time.Until(boundary) {
			time.Sleep(wait)
		}
		p.closeSecond(boundary.Unix())
	}
}

func (p *pod) closeSecond(boundary int64) {
	p.mu.Lock()
	n := 0
	for n < len(p.queue) && p.queue[n].expires <= boundary {
		n++
	}
	dropped := p.queue[:n:n]
	p.queue = p.queue[n:]
	t := p.tally(boundary - 1)
	t.Timeout += int64(n)
	t.Queue = int64(len(p.queue))
	p.closed = boundary - 1
	delete(p.rows, boundary-120)
	p.mu.Unlock()
	for _, r := range dropped {
		r.started <- time.Time{}
	}
}

// serveWork answers the requests between services.
func (p *pod) serveWork(listener net.Listener) error {
	for {
		conn, err := listener.Accept()
		if err != nil {
			return err
		}
		go p.converse(&wire{Conn: conn})
	}
}

func (p *pod) converse(w *wire) {
	defer w.Close()
	opened := time.Now()
	for {
		head, err := w.next()
		if err != nil {
			return
		}
		id, _ := strconv.ParseUint(field(head, "X-Id: "), 10, 64)
		status := p.work(id, field(head, "X-Retry: ") != "", field(head, "X-Solo: ") != "")
		last := p.stopping.Load() || time.Since(opened) > connectionLife
		answer := append(make([]byte, 0, 96), "HTTP/1.1 "...)
		answer = append(strconv.AppendInt(answer, int64(status), 10), ' ')
		answer = append(append(answer, http.StatusText(status)...), "\r\nContent-Length: 0"...)
		if last {
			answer = append(answer, "\r\nConnection: close"...)
		}
		if _, err := w.Write(append(answer, "\r\n\r\n"...)); err != nil || last {
			return
		}
	}
}

// field returns the value of one header line, or "" without it.
func field(head []byte, name string) string {
	_, rest, found := bytes.Cut(head, []byte("\r\n"+name))
	if !found {
		return ""
	}
	value, _, _ := bytes.Cut(rest, []byte("\r\n"))
	return string(value)
}

// work takes one request through the queue, the base latency and the calls, and returns the status.
func (p *pod) work(id uint64, again, solo bool) int {
	now := time.Now()
	item := &waiting{now, now.Unix() + p.Window, make(chan time.Time, 1)}

	p.mu.Lock()
	t := p.tally(now.Unix())
	if again {
		t.Retry++
	} else {
		t.New++
	}
	full := len(p.queue) >= p.limit
	if full {
		t.Overflow++
	} else {
		p.queue = append(p.queue, item)
	}
	p.mu.Unlock()
	if full {
		return http.StatusServiceUnavailable
	}
	select {
	case p.wake <- struct{}{}:
	default:
	}

	begin := <-item.started
	if begin.IsZero() {
		return http.StatusGatewayTimeout
	}
	end := begin.Add(p.Base)
	time.Sleep(time.Until(end))
	now = time.Now()
	p.mu.Lock()
	p.timer(now.Sub(end), now.Unix())
	p.mu.Unlock()

	// A failed call does not stop the next one: the simulator makes every call for each completion.
	status := http.StatusOK
	if !solo {
		for _, to := range chosen(p.Name, p.Calls, id) {
			if p.caller.call(to, id, false) != http.StatusOK {
				status = http.StatusBadGateway
			}
		}
	}
	return status
}

// report returns the closed seconds after "after". The collector also tells the pod the database's
// queue and the number of ready pods, which set its speed and its share of the queue limit.
func (p *pod) report(w http.ResponseWriter, r *http.Request) {
	query := r.URL.Query()
	after, _ := strconv.ParseInt(query.Get("after"), 10, 64)
	need, _ := strconv.ParseInt(query.Get("need"), 10, 64)
	p.mu.Lock()
	if queue, err := strconv.ParseFloat(query.Get("queue"), 64); err == nil {
		p.slow = 1 / (1 + p.Kappa*math.Max(0, queue/p.DatabaseQueue-p.Threshold))
	}
	if pods, err := strconv.Atoi(query.Get("pods")); err == nil && pods > 0 {
		p.limit = (p.Queue + pods - 1) / pods
	}
	for i := 0; p.closed < need && i < 200; i++ {
		p.mu.Unlock()
		time.Sleep(time.Millisecond)
		p.mu.Lock()
	}
	out := podRows{Service: p.Name, Closed: p.closed, Rows: []row{}}
	for second, t := range p.rows {
		if second > after && second <= p.closed {
			out.Rows = append(out.Rows, *t)
		}
	}
	p.mu.Unlock()
	sort.Slice(out.Rows, func(i, j int) bool { return out.Rows[i].Second < out.Rows[j].Second })
	reply(w, out)
}

func reply(w http.ResponseWriter, value any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(value)
}

func (p *pod) control() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/rows", p.report)
	mux.HandleFunc("/ready", func(w http.ResponseWriter, r *http.Request) {
		if !p.ready.Load() || p.stopping.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	})
	return mux
}

func serviceMain() {
	urls := map[string]string{}
	for _, to := range []string{"auth", "catalog", "order", "database"} {
		urls[to] = env("ADDRESS_" + strings.ToUpper(to))
	}
	p := newPod(settings{Name: env("SERVICE"), Rate: number("RATE"), Base: seconds(number("BASE_MS") / 1000),
		Queue: int(number("QUEUE")), Kappa: number("KAPPA"), Window: int64(number("TIMEOUT_SECONDS")),
		Retry: number("RETRY"), Calls: parsePairs(os.Getenv("CALLS")), DatabaseQueue: number("DATABASE_QUEUE"),
		Threshold: number("THRESHOLD"), Boot: seconds(number("BOOT_SECONDS")), Stop: seconds(number("STOP_SECONDS")),
	}, urls)
	p.run()
	listener, err := net.Listen("tcp", workPort)
	if err != nil {
		log.Fatal(err)
	}
	go func() { log.Fatal(p.serveWork(listener)) }()
	go func() { log.Fatal(http.ListenAndServe(controlPort, p.control())) }()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGTERM, os.Interrupt)
	select {
	case <-stop: // cancelled while starting: gone at once, as in the simulator
		return
	case <-time.After(p.Boot):
	}
	p.ready.Store(true)
	<-stop
	p.stopping.Store(true)
	time.Sleep(p.Stop)
}

// ------------------------------------------------------------------------------ sender

const (
	statusOpen     = 0 // no answer yet
	statusOK       = 1
	statusTimeout  = 2 // dropped from the Gateway's queue and not sent again
	statusRefused  = 3 // the Gateway's queue was full
	statusUpstream = 4 // a call behind the Gateway failed
	statusBroken   = 5 // the connection broke
)

type run struct {
	seed    uint32
	planned []uint32 // microseconds after the start
	late    []uint32 // microseconds between the planned and the actual moment
	latency []uint32 // microseconds between the planned moment and the answer
	status  []uint8
	begin   time.Time
	sent    atomic.Int64
	done    atomic.Int64
}

func newRun(planned []uint32, seed uint32) *run {
	r := &run{seed: seed, planned: planned}
	r.prepare()
	return r
}

func (r *run) prepare() {
	n := len(r.planned)
	r.late, r.latency, r.status = make([]uint32, n), make([]uint32, n), make([]uint8, n)
}

func (r *run) id(i int) uint64 { return uint64(r.seed)<<32 | uint64(i) }

func microseconds(d time.Duration) uint32 {
	return uint32(min(max(d.Microseconds(), 0), math.MaxUint32))
}

// play sends every request at its planned moment and returns when all are answered.
func (r *run) play(c *caller, to string, solo bool, begin time.Time) {
	r.begin = begin
	var open sync.WaitGroup
	for i, offset := range r.planned {
		planned := begin.Add(time.Duration(offset) * time.Microsecond)
		time.Sleep(time.Until(planned))
		open.Add(1)
		r.sent.Add(1)
		go func() {
			defer open.Done()
			r.late[i] = microseconds(time.Since(planned))
			status := c.call(to, r.id(i), solo)
			r.latency[i] = microseconds(time.Since(planned))
			switch status {
			case http.StatusOK:
				r.status[i] = statusOK
			case http.StatusGatewayTimeout:
				r.status[i] = statusTimeout
			case http.StatusServiceUnavailable:
				r.status[i] = statusRefused
			case http.StatusBadGateway:
				r.status[i] = statusUpstream
			default:
				r.status[i] = statusBroken
			}
			r.done.Add(1)
		}()
	}
	open.Wait()
}

func now() float64 { return float64(time.Now().UnixNano()) / 1e9 }

func senderMain() {
	urls := map[string]string{}
	for _, to := range []string{"gateway", "auth", "catalog", "order", "database"} {
		urls[to] = env("ADDRESS_" + strings.ToUpper(to))
	}
	c := newCaller("sender", urls, number("RETRY"))
	var mu sync.Mutex
	var current *run
	busy := false

	http.HandleFunc("/start", func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		query := r.URL.Query()
		at, atErr := strconv.ParseInt(query.Get("at"), 10, 64)
		seed, seedErr := strconv.ParseUint(query.Get("seed"), 10, 32)
		to := query.Get("to")
		if err != nil || atErr != nil || seedErr != nil || urls[to] == "" || len(body) == 0 || len(body)%4 != 0 {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		planned := make([]uint32, len(body)/4)
		if err := binary.Read(bytes.NewReader(body), binary.LittleEndian, planned); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if busy || time.Until(time.Unix(at, 0)) < time.Second {
			http.Error(w, "busy, or the start is less than a second away", http.StatusConflict)
			return
		}
		busy = true
		next := newRun(planned, uint32(seed))
		current = next
		go func() {
			next.play(c, to, query.Get("solo") == "1", time.Unix(at, 0))
			mu.Lock()
			busy = false
			mu.Unlock()
		}()
		reply(w, map[string]any{"requests": len(planned), "now": now()})
	})
	http.HandleFunc("/status", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		out := map[string]any{"now": now(), "busy": busy}
		if current != nil {
			out["requests"], out["sent"], out["done"] = len(current.planned), current.sent.Load(), current.done.Load()
		}
		reply(w, out)
	})
	// The three arrays one after another. Only for a finished run, so nothing is still being written.
	http.HandleFunc("/result", func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if current == nil || busy {
			http.Error(w, "no finished run", http.StatusConflict)
			return
		}
		binary.Write(w, binary.LittleEndian, current.late)
		binary.Write(w, binary.LittleEndian, current.latency)
		w.Write(current.status)
	})
	log.Fatal(http.ListenAndServe(workPort, nil))
}

// ------------------------------------------------------------------------------ collector

const keepSeconds = 7200 // longer than any run

type counts struct{ Ready, Pending, Terminating int }

// serviceRow adds up the pods of one service in one second. The pod counts are from its start.
type serviceRow struct {
	row
	counts
}

type meshRow struct {
	Second        int64
	DatabaseQueue int64 // at the start of the second
	Services      map[string]*serviceRow
	Missing       int     // ready pods whose numbers for this second have not come
	Stale         bool    // Kubernetes did not answer, so the pod counts are a second old
	Restarts      int     // of all containers so far
	Processor     float64 // share of all processors in use during the second
	FreeMemory    float64 // GiB
}

// podState is one pod as Kubernetes lists it.
type podState struct {
	name, service, address string
	ready, stopping        bool
}

// podRecord is everything known about one pod. The times are clock seconds, 0 if not seen.
type podRecord struct {
	Pod, Service          string
	Seen, Ready, Stopping int64
	rows                  []row
	after                 int64
	listed                int64   // the last second in which Kubernetes listed it
	owed                  []int64 // seconds in which this pod did not answer
}

func parsePods(body io.Reader) ([]podState, int, error) {
	var list struct {
		Items []struct {
			Metadata struct {
				Name, DeletionTimestamp string
				Labels                  map[string]string
			}
			Status struct {
				Phase, PodIP      string
				Conditions        []struct{ Type, Status string }
				ContainerStatuses []struct{ RestartCount int }
			}
		}
	}
	if err := json.NewDecoder(body).Decode(&list); err != nil {
		return nil, 0, err
	}
	var pods []podState
	restarts := 0
	for _, item := range list.Items {
		for _, container := range item.Status.ContainerStatuses {
			restarts += container.RestartCount
		}
		service := item.Metadata.Labels["service"]
		if service == "" || item.Status.Phase == "Succeeded" || item.Status.Phase == "Failed" {
			continue
		}
		pod := podState{name: item.Metadata.Name, service: service, stopping: item.Metadata.DeletionTimestamp != ""}
		if item.Status.PodIP != "" {
			pod.address = item.Status.PodIP + controlPort
		}
		for _, condition := range item.Status.Conditions {
			if condition.Type == "Ready" && condition.Status == "True" && !pod.stopping {
				pod.ready = true
			}
		}
		pods = append(pods, pod)
	}
	return pods, restarts, nil
}

func count(pods []podState) map[string]counts {
	out := map[string]counts{}
	for _, pod := range pods {
		n := out[pod.service]
		switch {
		case pod.stopping:
			n.Terminating++
		case pod.ready:
			n.Ready++
		default:
			n.Pending++
		}
		out[pod.service] = n
	}
	return out
}

type collector struct {
	list     func() ([]podState, int, error)
	database string // address of the database service, which has one pod
	client   *http.Client

	mu          sync.Mutex
	changed     *sync.Cond
	rows        map[int64]*meshRow
	pods        map[string]*podRecord
	last        []podState
	restarts    int
	closed      int64
	busy, total float64
}

func newCollector(list func() ([]podState, int, error), database string) *collector {
	c := &collector{list: list, database: database, client: &http.Client{Timeout: 300 * time.Millisecond},
		rows: map[int64]*meshRow{}, pods: map[string]*podRecord{}}
	c.changed = sync.NewCond(&c.mu)
	c.busy, c.total = processorTimes()
	return c
}

func (c *collector) fetch(address string, query string) (podRows, error) {
	var out podRows
	response, err := c.client.Get("http://" + address + "/rows?" + query)
	if err != nil {
		return out, err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return out, fmt.Errorf("status %d", response.StatusCode)
	}
	return out, json.NewDecoder(response.Body).Decode(&out)
}

// at returns the row of one second. The caller holds the lock.
func (c *collector) at(second int64) *meshRow {
	if c.rows[second] == nil {
		c.rows[second] = &meshRow{Second: second, Services: map[string]*serviceRow{}}
	}
	return c.rows[second]
}

func (m *meshRow) service(name string) *serviceRow {
	if m.Services[name] == nil {
		m.Services[name] = &serviceRow{}
	}
	return m.Services[name]
}

// merge adds a pod's new seconds to the totals. The caller holds the lock.
func (c *collector) merge(pod *podRecord, rows []row) {
	for _, r := range rows {
		if r.Second <= pod.after {
			continue
		}
		pod.after = r.Second
		pod.rows = append(pod.rows, r)
		s := c.at(r.Second).service(pod.Service)
		s.New, s.Retry, s.Done = s.New+r.New, s.Retry+r.Retry, s.Done+r.Done
		s.Overflow, s.Timeout, s.Wait = s.Overflow+r.Overflow, s.Timeout+r.Timeout, s.Wait+r.Wait
		s.Queue, s.Timers, s.Late = s.Queue+r.Queue, s.Timers+r.Timers, s.Late+r.Late
	}
	for _, second := range pod.owed {
		c.at(second).Missing--
	}
	pod.owed = nil
}

// step runs right after a second ends. The database comes first, because its queue sets the speed
// of the other services for the second that has just begun.
func (c *collector) step(boundary int64) {
	c.mu.Lock()
	after := boundary - 2
	for _, pod := range c.pods {
		if pod.Service == "database" && pod.Stopping == 0 {
			after = pod.after
		}
	}
	c.mu.Unlock()

	var database podRows
	var databaseErr error
	read := make(chan struct{})
	go func() {
		database, databaseErr = c.fetch(c.database, fmt.Sprintf("need=%d&after=%d", boundary-1, after))
		close(read)
	}()
	pods, restarts, listErr := c.list()
	<-read

	c.mu.Lock()
	if listErr != nil {
		pods, restarts = c.last, c.restarts
	}
	c.last, c.restarts = pods, restarts
	next := c.at(boundary)
	next.Stale, next.Restarts, next.FreeMemory = listErr != nil, restarts, freeMemory()
	busy, total := processorTimes()
	if total > c.total {
		c.at(boundary - 1).Processor = (busy - c.busy) / (total - c.total)
	}
	c.busy, c.total = busy, total
	number := count(pods)
	for name, n := range number {
		next.service(name).counts = n
	}
	for _, pod := range pods {
		record := c.pods[pod.name]
		if record == nil {
			record = &podRecord{Pod: pod.name, Service: pod.service, Seen: boundary}
			c.pods[pod.name] = record
		}
		record.listed = boundary
		if pod.ready && record.Ready == 0 {
			record.Ready = boundary
		}
		if pod.stopping && record.Stopping == 0 {
			record.Stopping = boundary
		}
	}
	if databaseErr == nil && len(database.Rows) > 0 {
		next.DatabaseQueue = database.Rows[len(database.Rows)-1].Queue
	} else if previous := c.rows[boundary-1]; previous != nil {
		next.DatabaseQueue = previous.DatabaseQueue
	}
	queue := next.DatabaseQueue
	c.mu.Unlock()

	var group sync.WaitGroup
	for _, pod := range pods {
		if pod.address == "" {
			continue
		}
		group.Add(1)
		go func() {
			defer group.Done()
			got, err := database, databaseErr
			if pod.service != "database" {
				c.mu.Lock()
				after := c.pods[pod.name].after
				c.mu.Unlock()
				got, err = c.fetch(pod.address, fmt.Sprintf("need=%d&after=%d&queue=%d&pods=%d", boundary-1, after,
					queue, number[pod.service].Ready))
			}
			c.mu.Lock()
			defer c.mu.Unlock()
			record := c.pods[pod.name]
			if err == nil {
				c.merge(record, got.Rows)
			} else if pod.ready {
				record.owed = append(record.owed, boundary-1)
				c.at(boundary-1).Missing++
			}
		}()
	}
	group.Wait()

	c.mu.Lock()
	c.closed = boundary - 1
	c.forget(boundary - keepSeconds)
	c.changed.Broadcast()
	c.mu.Unlock()
}

// forget drops everything older than the given second. The caller holds the lock.
func (c *collector) forget(second int64) {
	delete(c.rows, second)
	for name, pod := range c.pods {
		old := 0
		for old < len(pod.rows) && pod.rows[old].Second < second {
			old++
		}
		pod.rows = pod.rows[old:]
		if pod.listed < second {
			delete(c.pods, name)
		}
	}
}

func (c *collector) tick() {
	for {
		boundary := time.Now().Truncate(time.Second).Add(time.Second)
		for wait := time.Until(boundary); wait > 0; wait = time.Until(boundary) {
			time.Sleep(wait)
		}
		c.step(boundary.Unix())
	}
}

// serveRows answers as soon as second "need" is closed, or after a second without it.
func (c *collector) serveRows(w http.ResponseWriter, r *http.Request) {
	from, _ := strconv.ParseInt(r.URL.Query().Get("from"), 10, 64)
	need, _ := strconv.ParseInt(r.URL.Query().Get("need"), 10, 64)
	expired := false
	timer := time.AfterFunc(time.Second, func() {
		c.mu.Lock()
		expired = true
		c.changed.Broadcast()
		c.mu.Unlock()
	})
	defer timer.Stop()
	c.mu.Lock()
	for c.closed < need && !expired {
		c.changed.Wait()
	}
	rows := []*meshRow{}
	for second := from; second <= c.closed; second++ {
		if row := c.rows[second]; row != nil {
			rows = append(rows, row)
		}
	}
	raw, err := json.Marshal(map[string]any{"Now": now(), "Closed": c.closed, "Rows": rows, "State": c.rows[c.closed+1]})
	c.mu.Unlock()
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Write(raw)
}

func (c *collector) servePods(w http.ResponseWriter, r *http.Request) {
	from, _ := strconv.ParseInt(r.URL.Query().Get("from"), 10, 64)
	type record struct {
		podRecord
		Rows []row
	}
	out := []record{}
	c.mu.Lock()
	for _, pod := range c.pods {
		item := record{podRecord: *pod, Rows: []row{}}
		for _, r := range pod.rows {
			if r.Second >= from {
				item.Rows = append(item.Rows, r)
			}
		}
		if len(item.Rows) > 0 {
			out = append(out, item)
		}
	}
	c.mu.Unlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Pod < out[j].Pod })
	reply(w, out)
}

// kubernetesList reads the pods of this namespace with the pod's own service account.
func kubernetesList() func() ([]podState, int, error) {
	const folder = "/var/run/secrets/kubernetes.io/serviceaccount/"
	raw, err := os.ReadFile(folder + "ca.crt")
	if err != nil {
		log.Fatal(err)
	}
	namespace, err := os.ReadFile(folder + "namespace")
	if err != nil {
		log.Fatal(err)
	}
	authority := x509.NewCertPool()
	authority.AppendCertsFromPEM(raw)
	client := &http.Client{Timeout: 700 * time.Millisecond,
		Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: authority}}}
	url := fmt.Sprintf("https://%s/api/v1/namespaces/%s/pods", net.JoinHostPort(env("KUBERNETES_SERVICE_HOST"),
		env("KUBERNETES_SERVICE_PORT")), namespace)
	return func() ([]podState, int, error) {
		token, err := os.ReadFile(folder + "token") // Kubernetes renews this file
		if err != nil {
			return nil, 0, err
		}
		request, err := http.NewRequest(http.MethodGet, url, nil)
		if err != nil {
			return nil, 0, err
		}
		request.Header.Set("Authorization", "Bearer "+string(token))
		response, err := client.Do(request)
		if err != nil {
			return nil, 0, err
		}
		defer response.Body.Close()
		if response.StatusCode != http.StatusOK {
			return nil, 0, fmt.Errorf("the pod list came back with status %d", response.StatusCode)
		}
		return parsePods(response.Body)
	}
}

func collectorMain() {
	c := newCollector(kubernetesList(), env("CONTROL_DATABASE"))
	go c.tick()
	http.HandleFunc("/rows", c.serveRows)
	http.HandleFunc("/pods", c.servePods)
	log.Fatal(http.ListenAndServe(workPort, nil))
}

func processorTimes() (busy, total float64) {
	raw, err := os.ReadFile("/proc/stat")
	if err != nil {
		return 0, 0
	}
	line, _, _ := strings.Cut(string(raw), "\n")
	for i, field := range strings.Fields(line)[1:] {
		value, _ := strconv.ParseFloat(field, 64)
		if i < 8 { // guest time is already part of user time
			total += value
			if i != 3 && i != 4 { // idle, and idle while waiting for the disk
				busy += value
			}
		}
	}
	return busy, total
}

func freeMemory() float64 {
	raw, _ := os.ReadFile("/proc/meminfo")
	for _, line := range strings.Split(string(raw), "\n") {
		if fields := strings.Fields(line); len(fields) > 1 && fields[0] == "MemAvailable:" {
			value, _ := strconv.ParseFloat(fields[1], 64)
			return value / (1 << 20)
		}
	}
	return 0
}

func main() {
	roles := map[string]func(){"service": serviceMain, "sender": senderMain, "collector": collectorMain}
	if len(os.Args) != 2 || roles[os.Args[1]] == nil {
		log.Fatal("usage: mesh service|sender|collector")
	}
	roles[os.Args[1]]()
}

package main

import (
	"bytes"
	"context"
	"crypto/x509"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math/rand"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/couchbase/gocb/v2"
	vectorpkg "github.com/couchbase/gocb/v2/vector"
)

const (
	defaultWorkerCount   = 10 // Optimized for 8 vCPU with I/O-bound operations (embedding API + Couchbase)
	defaultSearchLimit   = 3  // Return 3 nearest neighbors
	defaultNumCandidates = 100
)

type config struct {
	EmbedEndpoint     string
	EmbedModelName    string
	EmbedAuthToken    string
	VectorField       string
	ClusterConnStr    string
	ClusterUsername   string
	ClusterPassword   string
	BucketName        string
	ScopeName         string
	SearchIndexName   string
	SearchLimit       int
	NumCandidates     int
	Questions         []string
	HTTPHeaders       map[string]string
	AdditionalHeaders map[string]string
}

type embeddingResponse struct {
	Data []struct {
		Embedding []float64 `json:"embedding"`
		Index     int       `json:"index"`
	} `json:"data"`
}

type result struct {
	question       string
	embedDuration  time.Duration
	searchDuration time.Duration
	hits           []vectorSearchResultItem // All search results
	err            error
}

type vectorSearchResultItem struct {
	TextToEmbed string `json:"text-to-embed"`
	FileName    string `json:"xmeta-data.filename"`
}

func main() {
	// gocb.SetLogger(gocb.DefaultStdioLogger())

	cfg, err := loadConfig()
	if err != nil {
		fmt.Fprintf(os.Stderr, "config error: %v\n", err)
		os.Exit(1)
	}

	workerCount := flag.Int("workers", defaultWorkerCount, "number of parallel workers")
	flag.Parse()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	certPath := "jason_demo_for_agora-root-certificate.txt"
	certData, err := os.ReadFile(certPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to read root CA file %s: %v\n", certPath, err)
		os.Exit(1)
	}
	rootCAs := x509.NewCertPool()
	if ok := rootCAs.AppendCertsFromPEM(certData); !ok {
		fmt.Fprintf(os.Stderr, "no certificates parsed from %s\n", certPath)
		os.Exit(1)
	}

	options := gocb.ClusterOptions{
		Authenticator: gocb.PasswordAuthenticator{
			Username: cfg.ClusterUsername,
			Password: cfg.ClusterPassword,
		},
		SecurityConfig: gocb.SecurityConfig{
			TLSRootCAs: rootCAs,
		},
	}

	if err := options.ApplyProfile(gocb.ClusterConfigProfileWanDevelopment); err != nil {
		fmt.Fprintf(os.Stderr, "cluster config profile error: %v\n", err)
	}

	cluster, err := gocb.Connect(cfg.ClusterConnStr, options)
	if err != nil {
		fmt.Fprintf(os.Stderr, "cluster connect error: %v\n", err)
		os.Exit(1)
	}

	bucket := cluster.Bucket(cfg.BucketName)

	err = bucket.WaitUntilReady(30*time.Second, nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to wait for bucket: %v\n", err)
		os.Exit(1)
	}

	log.Println("✅ Couchbase connection initialized successfully")

	// Optimize HTTP client for high concurrency
	transport := &http.Transport{
		MaxIdleConns:        *workerCount * 2, // Allow connections for all workers
		MaxIdleConnsPerHost: 100,              // Per-host connection pool
		IdleConnTimeout:     90 * time.Second,
	}
	httpClient := &http.Client{
		Timeout:   30 * time.Second,
		Transport: transport,
	}

	fmt.Printf("Starting %d workers (continuous mode - workers will loop until interrupted)...\n", *workerCount)
	fmt.Println("Press Ctrl+C to stop and see final statistics")

	results := make(chan result, 10000) // Buffered channel to avoid blocking

	// Setup signal handling for graceful shutdown
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, os.Interrupt, syscall.SIGTERM)

	var wg sync.WaitGroup
	for i := 0; i < *workerCount; i++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			worker(ctx, workerID, cluster, httpClient, cfg, results)
		}(i + 1)
	}

	// Close results channel when all workers are done
	go func() {
		wg.Wait()
		close(results)
	}()

	// Use atomic operations for global counters (lock-free)
	var (
		totalEmbed  atomic.Int64 // Store as nanoseconds (int64)
		totalSearch atomic.Int64 // Store as nanoseconds (int64)
		count       atomic.Int64
		failures    atomic.Int64
	)

	// Per-second aggregation using channels (lock-free)
	type secondStats struct {
		count     int
		embedSum  time.Duration
		searchSum time.Duration
		failures  int
	}

	// Channel to send aggregated stats for logging
	statsChan := make(chan *secondStats, 10)

	// Map to track per-second aggregators (protected by mutex only for map operations)
	type aggregator struct {
		stats *secondStats
		ch    chan *result
		wg    sync.WaitGroup // Ensures aggregator goroutine finishes before reading stats
	}
	aggregatorMu := sync.RWMutex{}
	aggregators := make(map[int64]*aggregator)

	// Number of result processing goroutines (2-4 for optimal performance)
	numProcessors := 4
	if *workerCount < 4 {
		numProcessors = 2
	}

	// Start per-second logging ticker
	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()

	done := make(chan bool)

	// Goroutine to log stats every second (receives from statsChan)
	go func() {
		for {
			select {
			case stats := <-statsChan:
				if stats.count > 0 {
					avgEmbed := stats.embedSum / time.Duration(stats.count)
					avgSearch := stats.searchSum / time.Duration(stats.count)
					fmt.Printf("[%s] Completed: %d jobs | Avg embed: %s | Avg search: %s | Failures: %d\n",
						time.Now().Format("15:04:05"), stats.count, avgEmbed, avgSearch, stats.failures)
				}
			case <-done:
				return
			}
		}
	}()

	// Goroutine to clean up old aggregators and trigger stats reporting
	go func() {
		for {
			select {
			case <-ticker.C:
				now := time.Now()
				currentSecond := now.Unix()
				prevSecond := currentSecond - 1

				aggregatorMu.Lock()
				// Get and remove aggregator for previous second
				if agg, exists := aggregators[prevSecond]; exists {
					// Close the channel to signal aggregator to finish
					close(agg.ch)
					// Remove from map before waiting (to avoid holding lock during wait)
					delete(aggregators, prevSecond)
					aggregatorMu.Unlock()
					// Wait for aggregator goroutine to finish processing
					agg.wg.Wait()
					// Send stats to logger (now safe to read stats)
					select {
					case statsChan <- agg.stats:
					default:
						// Channel full, skip (shouldn't happen with buffer)
					}
					aggregatorMu.Lock()
				}
				// Clean up aggregators older than previous second
				for sec := range aggregators {
					if sec < prevSecond-1 {
						if agg, exists := aggregators[sec]; exists {
							close(agg.ch)
							delete(aggregators, sec)
							aggregatorMu.Unlock()
							agg.wg.Wait()
							aggregatorMu.Lock()
						}
					}
				}
				aggregatorMu.Unlock()
			case <-done:
				return
			}
		}
	}()

	// Multiple result processing goroutines (eliminates single-goroutine bottleneck)
	var processorWg sync.WaitGroup
	resultsDone := make(chan bool)

	for i := 0; i < numProcessors; i++ {
		processorWg.Add(1)
		go func(processorID int) {
			defer processorWg.Done()
			for res := range results {
				// Update global counters atomically (lock-free)
				count.Add(1)

				completedAt := time.Now()
				second := completedAt.Unix()

				// Get or create aggregator for this second
				aggregatorMu.RLock()
				agg, exists := aggregators[second]
				aggregatorMu.RUnlock()

				if !exists {
					// Need to create new aggregator
					aggregatorMu.Lock()
					// Double-check after acquiring write lock
					if agg, exists = aggregators[second]; !exists {
						agg = &aggregator{
							stats: &secondStats{},
							ch:    make(chan *result, 100), // Buffer per-second channel
						}
						aggregators[second] = agg

						// Start aggregator goroutine for this second
						agg.wg.Add(1)
						go func(sec int64, agg *aggregator) {
							defer agg.wg.Done()
							for res := range agg.ch {
								if res.err != nil {
									failures.Add(1)
									agg.stats.failures++
									continue
								}

								agg.stats.count++
								agg.stats.embedSum += res.embedDuration
								agg.stats.searchSum += res.searchDuration

								// Update global totals atomically
								totalEmbed.Add(int64(res.embedDuration))
								totalSearch.Add(int64(res.searchDuration))
							}
						}(second, agg)
					}
					aggregatorMu.Unlock()
				}

				// Send result to per-second aggregator (non-blocking if possible)
				select {
				case agg.ch <- &res:
				default:
					// Channel full, this shouldn't happen with buffer, but handle gracefully
					// In practice, this indicates the aggregator is falling behind
					// For now, we'll block (but this is rare)
					agg.ch <- &res
				}
			}
		}(i)
	}

	// Close resultsDone when all processors finish
	go func() {
		processorWg.Wait()
		close(resultsDone)
	}()

	// Wait for interrupt signal
	<-sigChan
	fmt.Println("\n\nShutting down gracefully...")

	// Cancel context to stop all workers
	cancel()

	// Stop ticker
	close(done)
	ticker.Stop()

	// Wait for all workers to finish
	wg.Wait()

	// Wait for results processing to finish
	<-resultsDone

	// Flush any remaining stats from aggregators
	aggregatorMu.Lock()
	var aggsToWait []*aggregator
	for sec, agg := range aggregators {
		close(agg.ch)
		aggsToWait = append(aggsToWait, agg)
		delete(aggregators, sec)
	}
	aggregatorMu.Unlock()

	// Wait for all aggregators to finish processing
	for _, agg := range aggsToWait {
		agg.wg.Wait()
		if agg.stats.count > 0 {
			select {
			case statsChan <- agg.stats:
			default:
			}
		}
	}

	// Give logger a moment to process final stats
	time.Sleep(100 * time.Millisecond)
	close(statsChan)

	// Read final stats from logger channel
	timeout := time.NewTimer(500 * time.Millisecond)
	defer timeout.Stop()
	select {
	case stats := <-statsChan:
		if stats.count > 0 {
			avgEmbed := stats.embedSum / time.Duration(stats.count)
			avgSearch := stats.searchSum / time.Duration(stats.count)
			fmt.Printf("[%s] Completed: %d jobs | Avg embed: %s | Avg search: %s | Failures: %d\n",
				time.Now().Format("15:04:05"), stats.count, avgEmbed, avgSearch, stats.failures)
		}
	case <-timeout.C:
		// Timeout waiting for final stats
	}

	// Get final counts from atomic counters
	totalCount := int(count.Load())
	totalFailures := int(failures.Load())
	successes := totalCount - totalFailures
	totalEmbedNs := totalEmbed.Load()
	totalSearchNs := totalSearch.Load()

	fmt.Println("-----------------------------------------------------")
	fmt.Printf("Total jobs: %d | Success: %d | Failures: %d\n", totalCount, successes, totalFailures)
	if successes > 0 {
		fmt.Printf("Overall avg embed: %s | Overall avg search: %s\n",
			time.Duration(totalEmbedNs)/time.Duration(successes),
			time.Duration(totalSearchNs)/time.Duration(successes))
	}
}

func worker(
	ctx context.Context,
	workerID int,
	cluster *gocb.Cluster,
	httpClient *http.Client,
	cfg config,
	results chan<- result,
) {
	rng := rand.New(rand.NewSource(time.Now().UnixNano() + int64(workerID)))

	// Continuous loop - worker keeps going until context is cancelled
	for {
		// Check if context is cancelled
		select {
		case <-ctx.Done():
			return
		default:
		}

		// Pick a random question
		question := cfg.Questions[rng.Intn(len(cfg.Questions))]

		// Perform embed + vector search
		embedding, embedDuration, err := getEmbedding(ctx, httpClient, cfg, question)
		if err != nil {
			results <- result{
				question: question,
				err:      fmt.Errorf("worker %d embed error: %w", workerID, err),
			}
			continue // Keep going even on error
		}

		searchDuration, hits, err := performVectorSearch(ctx, cluster, cfg, embedding)
		if err != nil {
			results <- result{
				question:      question,
				embedDuration: embedDuration,
				err:           fmt.Errorf("worker %d vector search error: %w", workerID, err),
			}
			continue // Keep going even on error
		}

		// Send result and immediately continue to next iteration
		results <- result{
			question:       question,
			embedDuration:  embedDuration,
			searchDuration: searchDuration,
			hits:           hits,
		}
		// No delay - worker immediately starts next embed + search
	}
}

func loadConfig() (config, error) {
	required := []string{
		"EMBED_ENDPOINT",
		"EMBED_MODEL_NAME",
		"EMBED_AUTH_TOKEN",
		"CB_CONN_STR",
		"CB_USERNAME",
		"CB_PASSWORD",
		"CB_SEARCH_INDEX",
		"CB_VECTOR_FIELD",
		"CB_BUCKET_NAME",
		"CB_SCOPE_NAME",
	}

	missing := make([]string, 0)
	cfg := config{
		Questions: defaultQuestions(),
		HTTPHeaders: map[string]string{
			"Content-Type": "application/json",
		},
	}

	for _, key := range required {
		if os.Getenv(key) == "" {
			missing = append(missing, key)
		}
	}
	if len(missing) > 0 {
		return config{}, fmt.Errorf("missing required environment variables: %v", missing)
	}

	cfg.EmbedEndpoint = os.Getenv("EMBED_ENDPOINT")
	cfg.EmbedModelName = os.Getenv("EMBED_MODEL_NAME")
	cfg.EmbedAuthToken = os.Getenv("EMBED_AUTH_TOKEN")
	cfg.ClusterConnStr = os.Getenv("CB_CONN_STR")
	cfg.ClusterUsername = os.Getenv("CB_USERNAME")
	cfg.ClusterPassword = os.Getenv("CB_PASSWORD")
	cfg.SearchIndexName = os.Getenv("CB_SEARCH_INDEX")
	cfg.VectorField = os.Getenv("CB_VECTOR_FIELD")
	cfg.BucketName = os.Getenv("CB_BUCKET_NAME")
	cfg.ScopeName = os.Getenv("CB_SCOPE_NAME")

	if limitStr := os.Getenv("CB_SEARCH_LIMIT"); limitStr != "" {
		if v, err := strconv.Atoi(limitStr); err == nil && v > 0 {
			cfg.SearchLimit = v
		}
	}
	if cfg.SearchLimit == 0 {
		cfg.SearchLimit = defaultSearchLimit
	}

	if candidateStr := os.Getenv("CB_NUM_CANDIDATES"); candidateStr != "" {
		if v, err := strconv.Atoi(candidateStr); err == nil && v > 0 {
			cfg.NumCandidates = v
		}
	}
	if cfg.NumCandidates == 0 {
		cfg.NumCandidates = defaultNumCandidates
	}

	if extraHeaders := os.Getenv("EMBED_EXTRA_HEADERS_JSON"); extraHeaders != "" {
		headers := make(map[string]string)
		if err := json.Unmarshal([]byte(extraHeaders), &headers); err != nil {
			return config{}, fmt.Errorf("invalid EMBED_EXTRA_HEADERS_JSON: %w", err)
		}
		cfg.AdditionalHeaders = headers
	}

	return cfg, nil
}

func getEmbedding(ctx context.Context, httpClient *http.Client, cfg config, question string) ([]float64, time.Duration, error) {
	body := map[string]any{
		"input": []string{question},
		"model": cfg.EmbedModelName,
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, 0, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.EmbedEndpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, 0, err
	}

	for k, v := range cfg.HTTPHeaders {
		req.Header.Set(k, v)
	}
	for k, v := range cfg.AdditionalHeaders {
		req.Header.Set(k, v)
	}
	req.Header.Set("Authorization", "Bearer "+cfg.EmbedAuthToken)

	start := time.Now()
	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		content, _ := io.ReadAll(resp.Body)
		return nil, 0, fmt.Errorf("embedding request failed: status=%d body=%s", resp.StatusCode, string(content))
	}

	var embedResp embeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&embedResp); err != nil {
		return nil, 0, err
	}
	if len(embedResp.Data) == 0 || len(embedResp.Data[0].Embedding) == 0 {
		return nil, 0, errors.New("embedding response missing data")
	}
	return embedResp.Data[0].Embedding, time.Since(start), nil
}

func performVectorSearch(ctx context.Context, cluster *gocb.Cluster, cfg config, embedding []float64) (time.Duration, []vectorSearchResultItem, error) {
	vecValues := make([]float32, len(embedding))
	for i, v := range embedding {
		vecValues[i] = float32(v)
	}

	vectorQuery := vectorpkg.NewQuery(cfg.VectorField, vecValues)
	vectorQuery.NumCandidates(uint32(cfg.NumCandidates))
	vectorSearch := vectorpkg.NewSearch([]*vectorpkg.Query{vectorQuery}, nil)

	// opts := &gocb.SearchOptions{
	// 	Limit:   uint32(cfg.SearchLimit),
	// 	Timeout: 15 * time.Second,
	// }

	request := gocb.SearchRequest{
		VectorSearch: vectorSearch,
	}

	scope := cluster.Bucket(cfg.BucketName).Scope(cfg.ScopeName)

	start := time.Now()

	searchOpts := &gocb.SearchOptions{
		Fields: []string{"text-to-embed", "xmeta-data.filename"},
	}
	if cfg.SearchLimit > 0 {
		searchOpts.Limit = uint32(cfg.SearchLimit)
	}

	result, err := scope.Search(cfg.SearchIndexName, request, searchOpts)
	if err != nil {
		return 0, nil, err
	}

	defer result.Close()

	var hits []vectorSearchResultItem
	// Drain results to ensure the query finishes.
	for result.Next() {
		row := result.Row()
		fields := make(map[string]any)
		if err := row.Fields(&fields); err != nil {
			return 0, nil, err
		}

		text, _ := fields["text-to-embed"].(string)
		filename, _ := fields["xmeta-data.filename"].(string)

		hits = append(hits, vectorSearchResultItem{
			TextToEmbed: text,
			FileName:    filename,
		})
	}
	if err := result.Err(); err != nil {
		return 0, nil, err
	}

	time_since := time.Since(start)
	return time_since, hits, nil
}

func defaultQuestions() []string {
	return []string{
		"Where is Paris?",
		"How tall is Mount Everest?",
		"What is the capital of Australia?",
		"Explain quantum entanglement.",
		"Who wrote 'Pride and Prejudice'?",
		"How does photosynthesis work?",
		"Why is the sky blue?",
		"What causes tides in the ocean?",
		"Describe the theory of relativity in simple terms.",
		"Who won the FIFA World Cup in 2018?",
		"Name the largest planet in our solar system.",
		"What is machine learning?",
		"How do vaccines work?",
		"Explain blockchain technology.",
		"What is the GDP of Japan?",
		"Who painted the Mona Lisa?",
		"What are black holes?",
		"How does a combustion engine work?",
		"What is the population of Canada?",
		"Describe the human circulatory system.",
	}
}

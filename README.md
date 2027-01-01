# VectorDB

A simple vector database demo built in C++ with a browser UI.

It lets you:
- compare `HNSW`, `KD-Tree`, and `Brute Force`
- switch between `cosine`, `euclidean`, and `manhattan` distance
- explore a small demo dataset in the browser
- optionally use Ollama for document embeddings and local RAG

No Node.js, no database server, and no extra frontend setup are required. The C++ app serves everything from `http://localhost:8080`.

## Project Files

```text
VectorDB/
├── main.cpp
├── benchmark.cpp
├── httplib.h
├── index.html
└── README.md
```

## Quick Start

The project has two modes:

- Demo mode: search, compare algorithms, and use the UI without Ollama
- AI mode: use document embeddings and Ask AI with Ollama

### macOS

1. Install Apple's command line tools:

```bash
xcode-select --install
```

2. Verify the compiler and Git are available:

```bash
g++ --version
git --version
```

If you only want the demo search UI, you can skip Ollama and go straight to step 5.

3. Install Ollama if you want document search and RAG:
- Download the macOS app from `https://ollama.com/download`
- Move `Ollama.app` to `/Applications`
- Open it once so the `ollama` CLI is added to your system path

4. Pull the required Ollama models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

5. Clone the repo and enter it:

```bash
git clone https://github.com/Ayuga01/vector_db_from_scratch.git VectorDB
cd VectorDB
```

6. Build the app:

```bash
g++ -std=c++17 -O2 main.cpp -o db
```

7. Run it:

```bash
./db
```

8. Open your browser:

```text
http://localhost:8080
```

### Windows

1. Install `MSYS2`, then open the `MSYS2 UCRT64` terminal and run:

```bash
pacman -Syu
pacman -S mingw-w64-ucrt-x86_64-gcc
```

2. Add `C:\msys64\ucrt64\bin` to your `PATH`, then verify:

```powershell
g++ --version
```

If you only want the demo search UI, you can skip Ollama and go straight to step 4.

3. Install Ollama from `https://ollama.com/download`, then pull the models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

4. Clone the repo and build:

```powershell
git clone https://github.com/Ayuga01/vector_db_from_scratch.git VectorDB
cd VectorDB
g++ -std=c++17 -O2 main.cpp -o db -lws2_32
```

5. Start the app:

```powershell
.\db.exe
```

6. Open:

```text
http://localhost:8080
```

## Using the App

### Search

Use the demo vectors to compare:
- `HNSW`
- `KD-Tree`
- `Brute Force`

You can also switch between cosine, euclidean, and manhattan distance.

### Documents

Paste text into the Documents tab to:
- split it into chunks
- create embeddings with `nomic-embed-text`
- store those chunks in the document index

### Ask AI

Ask a question about the documents you inserted:
1. your question is embedded with Ollama
2. the closest chunks are retrieved
3. `llama3.2` generates the final answer

## Benchmark

`benchmark.cpp` measures query latency, single-threaded queries per second (QPS), and Recall@10 (the share of the true 10 nearest neighbors found) against exact brute-force search.

Results on all 1,000,000 vectors of [SIFT1M](http://corpus-texmex.irisa.fr/) (128 dimensions, euclidean distance):

| Index | Avg latency | p99 latency | QPS | Recall@10 | Speedup |
|---|---|---|---|---|---|
| Brute Force (sorts all distances, used in the app) | 81.88 ms | 83.17 ms | 12 | 100% | 0.3x |
| Brute Force (keeps a top-10 heap) | 26.90 ms | 27.11 ms | 37 | 100% | 1x |
| KD-Tree | 151.15 ms | 154.83 ms | 7 | 100% | 0.2x |
| HNSW (`ef=20`) | 0.167 ms | 0.287 ms | 5,995 | 86.74% | 161.2x |
| HNSW (`ef=50`, app default) | 0.315 ms | 0.421 ms | 3,175 | 96.07% | 85.4x |
| HNSW (`ef=100`) | 0.555 ms | 0.728 ms | 1,801 | 98.97% | 48.4x |
| HNSW (`ef=200`) | 0.993 ms | 1.330 ms | 1,007 | 99.81% | 27.1x |

Building the HNSW index took about 17 minutes on one thread. Brute force matches the dataset's official ground truth on 99.94% of neighbors, and the rest are exact distance ties.

Results on the first 100,000 vectors:

| Index | Avg latency | p99 latency | QPS | Recall@10 | Speedup |
|---|---|---|---|---|---|
| Brute Force (sorts all distances, used in the app) | 7.03 ms | 7.21 ms | 142 | 100% | 0.4x |
| Brute Force (keeps a top-10 heap) | 2.74 ms | 2.81 ms | 365 | 100% | 1x |
| KD-Tree | 11.46 ms | 12.60 ms | 87 | 100% | 0.2x |
| HNSW (`ef=20`) | 0.064 ms | 0.125 ms | 15,523 | 93.95% | 42.5x |
| HNSW (`ef=50`, app default) | 0.119 ms | 0.161 ms | 8,439 | 98.80% | 23.1x |
| HNSW (`ef=100`) | 0.207 ms | 0.293 ms | 4,825 | 99.78% | 13.2x |
| HNSW (`ef=200`) | 0.363 ms | 0.515 ms | 2,757 | 99.98% | 7.5x |

Measured on an Apple M6 with `-O2`, one thread, `M=16` and `ef_build=200`. HNSW uses 1,000 queries and the exact searches use 200. Each query is timed in several rounds and its fastest time is kept.

Speedup is relative to the faster brute-force version. Both brute-force versions are this project's own scalar code, so an optimized SIMD scan would narrow the gap. KD-Tree is slower than brute force here because it can rarely skip branches in 128 dimensions.

Run it on synthetic data:

```bash
g++ -std=c++17 -O2 benchmark.cpp -o benchmark
./benchmark
```

Or reproduce the 100,000-vector SIFT1M results (160 MB download, takes a minute or two to run):

```bash
curl -O ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf sift.tar.gz
./benchmark --sift sift 100000 1000 20,50,100,200
```

For the full 1M results, which take about 20 minutes:

```bash
./benchmark --sift sift 1000000 1000 20,50,100,200
```

## API

The server runs at `http://localhost:8080`.

### Demo endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | Search demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare all 3 algorithms |
| `GET` | `/items` | List demo vectors |
| `POST` | `/insert` | Insert a demo vector |
| `DELETE` | `/delete/:id` | Delete a demo vector |
| `GET` | `/hnsw-info` | Show HNSW graph stats |
| `GET` | `/stats` | Show database stats |

### Document endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/doc/insert` | Embed and store a document |
| `GET` | `/doc/list` | List stored document chunks |
| `DELETE` | `/doc/delete/:id` | Delete a stored chunk |
| `POST` | `/doc/ask` | Retrieve context and generate an answer |
| `GET` | `/status` | Check Ollama/model status |

### Example requests

```bash
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

```bash
curl -X POST http://localhost:8080/doc/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is dynamic programming?","k":3}'
```

## Common Issues

| Problem | Fix |
|---|---|
| `g++: command not found` | Install Xcode Command Line Tools on macOS or GCC through MSYS2 on Windows |
| `Ollama: OFFLINE` | Start Ollama or run `ollama serve` |
| `ollama: command not found` on macOS | Open `Ollama.app` once after installing it |
| Port `8080` is already in use | Stop the process using that port, then restart the app |
| AI answers are slow | `llama3.2` can be slow on CPU-only systems |

## Faster Model Option

If `llama3.2` feels too slow, try the smaller model:

```bash
ollama pull llama3.2:1b
```

Then update the `genModel` value in `main.cpp`, rebuild, and restart the app.


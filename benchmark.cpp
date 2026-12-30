// =====================================================================
//  benchmark.cpp — standalone ANN benchmark harness for VectorDB
//
//  Measures, on synthetic clustered vectors or the SIFT1M dataset:
//    - Recall@10 of HNSW / KD-Tree vs exact brute-force ground truth
//    - Average query latency (microseconds) for all three indexes
//    - Speedup of HNSW over brute force
//
//  The index implementations (BruteForce, KDTree, HNSW) mirror the ones
//  in main.cpp so results are representative of the live app.
//
//  Build:  g++ -std=c++17 -O2 benchmark.cpp -o benchmark
//  Run:    ./benchmark                 (defaults: 10000 vectors, 128 dims)
//          ./benchmark 20000 256 500   (N dims queries)
//          ./benchmark 10000 128 200 euclidean
//          ./benchmark --sift DIR 100000 1000 50   (DIR N queries ef)
//
//  SIFT1M: http://corpus-texmex.irisa.fr/ (sift.tar.gz). DIR is the
//  extracted folder with sift_base.fvecs and sift_query.fvecs. The first N
//  base vectors are indexed; distance is euclidean.
// =====================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// =====================================================================
//  DATA TYPES
// =====================================================================

struct VectorItem {
  int id;
  std::vector<float> emb;
};

using DistFn =
    std::function<float(const std::vector<float> &, const std::vector<float> &)>;

// =====================================================================
//  DISTANCE METRICS  (match main.cpp)
// =====================================================================

float euclidean(const std::vector<float> &a, const std::vector<float> &b) {
  float s = 0;
  for (int i = 0; i < (int)a.size(); i++) {
    float d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

float cosine(const std::vector<float> &a, const std::vector<float> &b) {
  float dot = 0, na = 0, nb = 0;
  for (int i = 0; i < (int)a.size(); i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-9f || nb < 1e-9f)
    return 1.0f;
  return 1.0f - dot / (std::sqrt(na) * std::sqrt(nb));
}

float manhattan(const std::vector<float> &a, const std::vector<float> &b) {
  float s = 0;
  for (int i = 0; i < (int)a.size(); i++)
    s += std::abs(a[i] - b[i]);
  return s;
}

DistFn getDistFn(const std::string &m) {
  if (m == "euclidean")
    return euclidean;
  if (m == "manhattan")
    return manhattan;
  return cosine;
}

// =====================================================================
//  BRUTE FORCE  (exact — used as ground truth)
// =====================================================================

class BruteForce {
public:
  std::vector<VectorItem> items;

  void insert(const VectorItem &v) { items.push_back(v); }

  std::vector<std::pair<float, int>> knn(const std::vector<float> &q, int k,
                                         DistFn dist) {
    if (k <= 0)
      return {};
    std::vector<std::pair<float, int>> r;
    r.reserve(items.size());
    for (auto &v : items)
      r.push_back({dist(q, v.emb), v.id});
    std::sort(r.begin(), r.end());
    if ((int)r.size() > k)
      r.resize(k);
    return r;
  }
};

// =====================================================================
//  KD-TREE  (mirrors main.cpp)
// =====================================================================

struct KDNode {
  VectorItem item;
  KDNode *left = nullptr;
  KDNode *right = nullptr;
  explicit KDNode(const VectorItem &v) : item(v) {}
};

class KDTree {
  KDNode *root = nullptr;    // raw vectors: euclidean, manhattan
  KDNode *cosRoot = nullptr; // unit-length vectors: cosine
  int dims;

  static std::vector<float> normalized(std::vector<float> v) {
    float n = 0;
    for (float x : v)
      n += x * x;
    n = std::sqrt(n);
    if (n > 0)
      for (float &x : v)
        x /= n;
    return v;
  }

  static bool isCosine(const DistFn &dist) {
    auto fn = dist.target<float (*)(const std::vector<float> &,
                                    const std::vector<float> &)>();
    return fn && *fn == cosine;
  }

  void destroy(KDNode *n) {
    if (!n)
      return;
    destroy(n->left);
    destroy(n->right);
    delete n;
  }

  KDNode *ins(KDNode *n, const VectorItem &v, int d) {
    if (!n)
      return new KDNode(v);
    int ax = d % dims;
    if (v.emb[ax] < n->item.emb[ax])
      n->left = ins(n->left, v, d + 1);
    else
      n->right = ins(n->right, v, d + 1);
    return n;
  }

  void knn(KDNode *n, const std::vector<float> &q, int k, int d, DistFn dist,
           bool cos, std::priority_queue<std::pair<float, int>> &heap) {
    if (!n)
      return;
    float dn = dist(q, n->item.emb);
    if ((int)heap.size() < k || dn < heap.top().first) {
      heap.push({dn, n->item.id});
      if ((int)heap.size() > k)
        heap.pop();
    }
    int ax = d % dims;
    float diff = q[ax] - n->item.emb[ax];
    KDNode *closer = diff < 0 ? n->left : n->right;
    KDNode *farther = diff < 0 ? n->right : n->left;
    knn(closer, q, k, d + 1, dist, cos, heap);
    // Smallest distance possible across the split. For unit vectors, cosine
    // distance is |a - b|^2 / 2, so the axis gap gives diff^2 / 2.
    float bound = cos ? diff * diff / 2 : std::abs(diff);
    if ((int)heap.size() < k || bound < heap.top().first)
      knn(farther, q, k, d + 1, dist, cos, heap);
  }

public:
  explicit KDTree(int d) : dims(d) {}
  ~KDTree() {
    destroy(root);
    destroy(cosRoot);
  }

  void insert(const VectorItem &v) {
    root = ins(root, v, 0);
    VectorItem unit = v;
    unit.emb = normalized(v.emb);
    cosRoot = ins(cosRoot, unit, 0);
  }

  std::vector<std::pair<float, int>> knn(const std::vector<float> &q, int k,
                                         DistFn dist) {
    if (k <= 0)
      return {};
    std::priority_queue<std::pair<float, int>> heap;
    if (isCosine(dist))
      knn(cosRoot, normalized(q), k, 0, dist, true, heap);
    else
      knn(root, q, k, 0, dist, false, heap);
    std::vector<std::pair<float, int>> r;
    while (!heap.empty()) {
      r.push_back(heap.top());
      heap.pop();
    }
    std::sort(r.begin(), r.end());
    return r;
  }
};

// =====================================================================
//  HNSW  (mirrors main.cpp)
// =====================================================================

class HNSW {
  struct Node {
    VectorItem item;
    int maxLyr;
    std::vector<std::vector<int>> nbrs;
  };

  std::unordered_map<int, Node> G;
  int M, M0, ef_build;
  float mL;
  int topLayer = -1;
  int entryPt = -1;
  std::mt19937 rng;

  int randLevel() {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    return (int)std::floor(-std::log(u(rng)) * mL);
  }

  std::vector<std::pair<float, int>> searchLayer(const std::vector<float> &q,
                                                 int ep, int ef, int lyr,
                                                 DistFn dist) {
    std::unordered_map<int, bool> vis;
    std::priority_queue<std::pair<float, int>,
                        std::vector<std::pair<float, int>>, std::greater<>>
        cands;
    std::priority_queue<std::pair<float, int>> found;

    float d0 = dist(q, G[ep].item.emb);
    vis[ep] = true;
    cands.push({d0, ep});
    found.push({d0, ep});

    while (!cands.empty()) {
      auto [cd, cid] = cands.top();
      cands.pop();
      if ((int)found.size() >= ef && cd > found.top().first)
        break;
      if (lyr >= (int)G[cid].nbrs.size())
        continue;
      for (int nid : G[cid].nbrs[lyr]) {
        if (vis[nid] || !G.count(nid))
          continue;
        vis[nid] = true;
        float nd = dist(q, G[nid].item.emb);
        if ((int)found.size() < ef || nd < found.top().first) {
          cands.push({nd, nid});
          found.push({nd, nid});
          if ((int)found.size() > ef)
            found.pop();
        }
      }
    }

    std::vector<std::pair<float, int>> res;
    while (!found.empty()) {
      res.push_back(found.top());
      found.pop();
    }
    std::sort(res.begin(), res.end());
    return res;
  }

  // Diverse neighbor selection (HNSW paper, Algorithm 4). cands must be sorted
  // by distance to the base node. A candidate is kept only if it is closer to
  // the base than to every neighbor already kept; spare slots are filled with
  // the nearest rejects. Keeping just the closest maxM instead cuts the links
  // between clusters and leaves most of the graph unreachable.
  std::vector<int> selectNbrs(const std::vector<std::pair<float, int>> &cands,
                              int maxM, const DistFn &dist) {
    std::vector<int> r, rejected;
    for (auto &[d, id] : cands) {
      if ((int)r.size() >= maxM)
        break;
      bool diverse = true;
      for (int kept : r)
        if (dist(G[id].item.emb, G[kept].item.emb) < d) {
          diverse = false;
          break;
        }
      (diverse ? r : rejected).push_back(id);
    }
    for (int id : rejected) {
      if ((int)r.size() >= maxM)
        break;
      r.push_back(id);
    }
    return r;
  }

public:
  HNSW(int m = 16, int efBuild = 200)
      : M(m), M0(2 * m), ef_build(efBuild), mL(1.0f / std::log((float)m)),
        rng(42) {}

  void insert(const VectorItem &item, DistFn dist) {
    int id = item.id;
    int lvl = randLevel();
    G[id] = {item, lvl, std::vector<std::vector<int>>(lvl + 1)};

    if (entryPt == -1) {
      entryPt = id;
      topLayer = lvl;
      return;
    }

    int ep = entryPt;
    for (int lc = topLayer; lc > lvl; lc--) {
      if (lc < (int)G[ep].nbrs.size()) {
        auto W = searchLayer(item.emb, ep, 1, lc, dist);
        if (!W.empty())
          ep = W[0].second;
      }
    }
    for (int lc = std::min(topLayer, lvl); lc >= 0; lc--) {
      auto W = searchLayer(item.emb, ep, ef_build, lc, dist);
      int maxM = (lc == 0) ? M0 : M;
      auto sel = selectNbrs(W, maxM, dist);
      G[id].nbrs[lc] = sel;

      for (int nid : sel) {
        if (!G.count(nid))
          continue;
        if ((int)G[nid].nbrs.size() <= lc)
          G[nid].nbrs.resize(lc + 1);
        auto &conn = G[nid].nbrs[lc];
        conn.push_back(id);
        if ((int)conn.size() > maxM) {
          std::vector<std::pair<float, int>> ds;
          for (int c : conn)
            if (G.count(c))
              ds.push_back({dist(G[nid].item.emb, G[c].item.emb), c});
          std::sort(ds.begin(), ds.end());
          conn = selectNbrs(ds, maxM, dist);
        }
      }
      if (!W.empty())
        ep = W[0].second;
    }
    if (lvl > topLayer) {
      topLayer = lvl;
      entryPt = id;
    }
  }

  std::vector<std::pair<float, int>> knn(const std::vector<float> &q, int k,
                                         int ef, DistFn dist) {
    if (entryPt == -1 || k <= 0)
      return {};
    int ep = entryPt;
    for (int lc = topLayer; lc > 0; lc--) {
      if (lc < (int)G[ep].nbrs.size()) {
        auto W = searchLayer(q, ep, 1, lc, dist);
        if (!W.empty())
          ep = W[0].second;
      }
    }
    auto W = searchLayer(q, ep, std::max(ef, k), 0, dist);
    if ((int)W.size() > k)
      W.resize(k);
    return W;
  }

  size_t size() const { return G.size(); }
};

// =====================================================================
//  SYNTHETIC DATASET  (clustered, embedding-like)
//
//  Real embeddings are clustered, not uniform noise. We draw C cluster
//  centers, then sample points around them with Gaussian jitter. This
//  makes nearest-neighbor structure meaningful, so recall is a fair test.
// =====================================================================

std::vector<std::vector<float>> makeDataset(int n, int dims, int clusters,
                                            unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> centerDist(0.0f, 1.0f);
  std::normal_distribution<float> jitter(0.0f, 0.15f);
  std::uniform_int_distribution<int> pick(0, clusters - 1);

  std::vector<std::vector<float>> centers(clusters,
                                          std::vector<float>(dims));
  for (auto &c : centers)
    for (auto &x : c)
      x = centerDist(rng);

  std::vector<std::vector<float>> data(n, std::vector<float>(dims));
  for (int i = 0; i < n; i++) {
    int c = pick(rng);
    for (int d = 0; d < dims; d++)
      data[i][d] = centers[c][d] + jitter(rng);
  }
  return data;
}

// =====================================================================
//  SIFT DATASET
// =====================================================================

// Read up to n vectors from an .fvecs file: each is an int32 dimension
// followed by that many float32 values, little-endian.
std::vector<std::vector<float>> readFvecs(const std::string &path, int n,
                                          int dims) {
  std::ifstream f(path, std::ios::binary);
  std::vector<std::vector<float>> data;
  std::int32_t d = 0;
  while ((int)data.size() < n && f.read((char *)&d, sizeof d) && d == dims) {
    std::vector<float> v(dims);
    if (!f.read((char *)v.data(), dims * sizeof(float)))
      break;
    data.push_back(std::move(v));
  }
  return data;
}

// =====================================================================
//  METRICS
// =====================================================================

// Recall@k = |approx_topk ∩ exact_topk| / k, averaged over queries.
double recallAt(const std::vector<std::pair<float, int>> &approx,
                const std::vector<std::pair<float, int>> &exact, int k) {
  std::unordered_set<int> truth;
  for (int i = 0; i < (int)exact.size() && i < k; i++)
    truth.insert(exact[i].second);
  if (truth.empty())
    return 0.0;
  int hit = 0;
  for (int i = 0; i < (int)approx.size() && i < k; i++)
    if (truth.count(approx[i].second))
      hit++;
  return (double)hit / (double)truth.size();
}

template <typename F> long long timeUs(F fn) {
  auto t0 = std::chrono::high_resolution_clock::now();
  fn();
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::high_resolution_clock::now() - t0)
      .count();
}

// =====================================================================
//  MAIN
// =====================================================================

int main(int argc, char **argv) {
  int N = 10000;   // dataset size
  int DIMS = 128;  // dimensionality
  int Q = 200;     // number of query vectors
  std::string metric = "cosine";
  int EF = 50;            // HNSW query-time beam width (matches main.cpp default)
  const int K = 10;       // Recall@K
  const int CLUSTERS = 200;
  const unsigned SEED = 42;

  const bool sift = argc > 1 && std::string(argv[1]) == "--sift";
  if (sift) {
    if (argc < 3) {
      std::cerr << "usage: ./benchmark --sift DIR [N] [queries] [ef]\n";
      return 1;
    }
    N = argc > 3 ? std::stoi(argv[3]) : 100000;
    Q = argc > 4 ? std::stoi(argv[4]) : 1000;
    if (argc > 5)
      EF = std::stoi(argv[5]);
    metric = "euclidean";
  } else {
    if (argc > 1)
      N = std::stoi(argv[1]);
    if (argc > 2)
      DIMS = std::stoi(argv[2]);
    if (argc > 3)
      Q = std::stoi(argv[3]);
    if (argc > 4)
      metric = argv[4];
    if (argc > 5)
      EF = std::stoi(argv[5]);
  }

  DistFn dist = getDistFn(metric);

  std::cout << "===============================================\n";
  std::cout << "  VectorDB ANN Benchmark\n";
  std::cout << "===============================================\n";
  std::cout << "  dataset : " << (sift ? "SIFT1M" : "synthetic") << "\n";
  std::cout << "  vectors : " << N << "\n";
  std::cout << "  dims    : " << DIMS << "\n";
  std::cout << "  queries : " << Q << "\n";
  std::cout << "  metric  : " << metric << "\n";
  std::cout << "  k       : " << K << "   (Recall@" << K << ")\n";
  std::cout << "  HNSW ef : " << EF << "   M=16  ef_build=200\n";
  std::cout << "-----------------------------------------------\n";

  // ---- load or generate data ----------------------------------------
  std::vector<std::vector<float>> data, queries;
  if (sift) {
    const std::string dir = argv[2];
    std::cout << "Loading SIFT vectors..." << std::endl;
    data = readFvecs(dir + "/sift_base.fvecs", N, DIMS);
    queries = readFvecs(dir + "/sift_query.fvecs", Q, DIMS);
    if ((int)data.size() != N || (int)queries.size() != Q) {
      std::cerr << "Could not read " << N << " base and " << Q
                << " query vectors from " << dir << "\n";
      return 1;
    }
  } else {
    std::cout << "Generating clustered dataset..." << std::endl;
    // Draw data and queries in one call so they share cluster centers, then
    // hold out the last Q points as queries (never inserted in an index).
    data = makeDataset(N + Q, DIMS, CLUSTERS, SEED);
    queries.assign(data.begin() + N, data.end());
    data.resize(N);
  }

  // ---- build indexes ------------------------------------------------
  BruteForce bf;
  KDTree kdt(DIMS);
  HNSW hnsw(16, 200);

  std::cout << "Building indexes..." << std::endl;
  for (int i = 0; i < N; i++) {
    VectorItem v{i, data[i]};
    bf.insert(v);
    kdt.insert(v);
  }
  long long hnswBuildMs = timeUs([&] {
                            for (int i = 0; i < N; i++)
                              hnsw.insert({i, data[i]}, dist);
                          }) /
                          1000;
  std::cout << "HNSW build time: " << hnswBuildMs << " ms\n";
  std::cout << "-----------------------------------------------\n";

  // ---- run queries --------------------------------------------------
  long long bfTotal = 0, kdTotal = 0, hnswTotal = 0;
  double hnswRecall = 0, kdRecall = 0;

  for (int i = 0; i < Q; i++) {
    const auto &q = queries[i];

    std::vector<std::pair<float, int>> bfRes, kdRes, hnswRes;
    bfTotal += timeUs([&] { bfRes = bf.knn(q, K, dist); });
    kdTotal += timeUs([&] { kdRes = kdt.knn(q, K, dist); });
    hnswTotal += timeUs([&] { hnswRes = hnsw.knn(q, K, EF, dist); });

    hnswRecall += recallAt(hnswRes, bfRes, K); // bf = ground truth
    kdRecall += recallAt(kdRes, bfRes, K);
  }

  double bfAvg = (double)bfTotal / Q;
  double kdAvg = (double)kdTotal / Q;
  double hnswAvg = (double)hnswTotal / Q;
  hnswRecall = 100.0 * hnswRecall / Q;
  kdRecall = 100.0 * kdRecall / Q;

  // ---- report -------------------------------------------------------
  std::cout << std::fixed << std::setprecision(1);
  std::cout << "\nRESULTS (averaged over " << Q << " queries)\n";
  std::cout << "-----------------------------------------------\n";
  std::cout << std::left << std::setw(14) << "Algorithm" << std::right
            << std::setw(14) << "Avg latency" << std::setw(14) << "Recall@" << K
            << "\n";
  std::cout << "-----------------------------------------------\n";
  std::cout << std::left << std::setw(14) << "Brute Force" << std::right
            << std::setw(11) << bfAvg << " us" << std::setw(12) << 100.0
            << " %  (ground truth)\n";
  std::cout << std::left << std::setw(14) << "KD-Tree" << std::right
            << std::setw(11) << kdAvg << " us" << std::setw(12) << kdRecall
            << " %\n";
  std::cout << std::left << std::setw(14) << "HNSW" << std::right
            << std::setw(11) << hnswAvg << " us" << std::setw(12) << hnswRecall
            << " %\n";
  std::cout << "-----------------------------------------------\n";

  if (hnswAvg > 0)
    std::cout << "HNSW speedup vs brute force: " << std::setprecision(2)
              << (bfAvg / hnswAvg) << "x\n";
  std::cout << "===============================================\n";
  return 0;
}

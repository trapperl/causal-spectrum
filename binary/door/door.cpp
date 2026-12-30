// door.cpp - the swap rule on small action worlds (design 168, section 8A).
//
// Two histories share a state exactly when every allowed future experiment
// gives the same distribution of observations. The learner sees only byte
// packets (pixels, audio samples, text bytes) and which actions are legal.
// It never sees labels such as "click" or "open". Integer arithmetic only.
//
//   g++ -std=c++17 -O2 -Wall -Wextra binary/door/door.cpp -o door && ./door
//
// Exit status 0 means every expected result and every independent check held.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <vector>
using namespace std;
typedef uint64_t u64;
typedef unsigned __int128 u128;

enum { OBSERVE = 0, PRESS, PULL, STOP, QUOTE, KNOCK, NACT };
static const char *ACTN[NACT] = {"observe", "press", "pull", "stop", "quote", "knock"};

// ---------- byte packets (generator side) ----------
static string chan(char tag, bool present, const string &payload) {
  string s;
  s += tag;
  s += char(present ? 1 : 0);
  if (present) {
    s += char(payload.size() & 255);
    s += char(payload.size() >> 8);
    s += payload;
  }
  return s;
}
// 4x4 grey image: 0 shut handle up, 1 shut handle down, 2 open
static string img(int st) {
  string p(16, char(200));
  for (int r = 0; r < 4; r++)
    for (int c = 1; c < 3; c++) p[r * 4 + c] = char(st == 2 ? 250 : 60);
  if (st != 2) p[1 * 4 + 2] = char(st == 1 ? 120 : 220);
  return p;
}
// eight signed samples: 0 silence, 1 click, 2 creak, 3 rattle
static string snd(int k) {
  static const int8_t T[4][8] = {{0, 0, 0, 0, 0, 0, 0, 0},
                                 {0, 0, 90, -90, 40, -20, 0, 0},
                                 {10, 30, 50, 30, 10, -10, -30, -10},
                                 {60, -60, 60, -60, 60, -60, 0, 0}};
  string s;
  for (int i = 0; i < 8; i++) s += char(uint8_t(T[k][i]));
  return s;
}
// sound < 0 means the microphone recorded nothing (missing, not silence)
static string obs(int image, int sound, const string *text) {
  string o = chan('I', true, img(image));
  o += sound < 0 ? chan('S', false, "") : chan('S', true, snd(sound));
  if (text) o += chan('T', true, *text);
  return o;
}

// ---------- worlds (generator side; never shown to the learner) ----------
struct Branch { u64 w; string o; int child; };
struct WNode { map<int, vector<Branch>> acts; string label; };  // keys = legal menu
struct World {
  vector<WNode> n;
  World() { n.push_back({}); }
  int node(const string &l = "") { n.push_back({}); n.back().label = l; return int(n.size()) - 1; }
  void add(int at, int a, u64 w, const string &o, int child) { n[at].acts[a].push_back({w, o, child}); }
  void menu(int at, int a) { n[at].acts[a]; }
};
struct Spec {
  string label; int sound; string text;
  vector<tuple<u64, int, int>> pull;      // weight, image, sound after press then pull
  bool quote = false;                     // an action that reads the wording back
  vector<pair<u64, int>> knock = {};      // weight, sound after pull then knock
};
static void addHistory(World &W, const Spec &s) {
  int h = W.node(s.label);
  W.add(0, OBSERVE, 1, obs(0, s.sound, &s.text), h);
  W.add(h, PULL, 1, obs(0, 0, nullptr), W.node());  // pulling first does nothing
  int hp = W.node();
  W.add(h, PRESS, 1, obs(1, 0, nullptr), hp);
  if (s.quote) W.add(h, QUOTE, 1, chan('T', true, s.text), W.node());
  W.menu(hp, PULL);  // legal even if a table has no data for it
  W.add(hp, STOP, 1, string("\x7f", 1), W.node());
  for (auto &[w, im, sd] : s.pull) {
    int c = W.node();
    W.add(hp, PULL, w, obs(im, sd, nullptr), c);
    if (!s.knock.empty()) {
      W.add(c, STOP, 1, string("\x7f", 1), W.node());
      for (auto &[kw, ks] : s.knock) W.add(c, KNOCK, kw, chan('S', true, snd(ks)), W.node());
    }
  }
}
static const string Q1 = "Will it open?", Q2 = "Will the door open?";
static vector<tuple<u64, int, int>> OPENS = {{1, 2, 2}}, SHUT = {{1, 1, 3}};

// ---------- the learner's memory: a tree of observed histories ----------
struct LNode { set<int> menu; map<int, map<string, pair<u64, int>>> rows; };
struct Trie {
  vector<LNode> n;
  map<int, string> label;  // scorer-side names, for printing only
  Trie() { n.push_back({}); }
  int child(int at, int a, const string &o) {
    auto it = n[at].rows[a].find(o);
    if (it != n[at].rows[a].end()) return it->second.second;
    int c = int(n.size());
    n.push_back({});
    n[at].rows[a][o] = {0, c};
    return c;
  }
};
// complete table: counts are the world's exact integer weights
static void copyWorld(const World &W, int wn, Trie &T, int tn) {
  for (auto &[a, brs] : W.n[wn].acts) {
    T.n[tn].menu.insert(a);
    T.n[tn].rows[a];
    for (auto &b : brs) {
      int c = T.child(tn, a, b.o);
      T.n[tn].rows[a][b.o].first += b.w;
      if (!W.n[b.child].label.empty()) T.label[c] = W.n[b.child].label;
      copyWorld(W, b.child, T, c);
    }
  }
}
static u64 rng_s = 0x168d00e;
static u64 rnd() {
  u64 z = (rng_s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
// one sampled episode: random legal actions, outcomes drawn from the world
static void episode(const World &W, Trie &T) {
  int wn = 0, tn = 0;
  for (;;) {
    auto &acts = W.n[wn].acts;
    for (auto &kv : acts) { T.n[tn].menu.insert(kv.first); T.n[tn].rows[kv.first]; }
    if (acts.empty()) return;
    auto it = acts.begin();
    advance(it, rnd() % acts.size());
    u64 tot = 0;
    for (auto &b : it->second) tot += b.w;
    u64 r = rnd() % tot;
    const Branch *pick = nullptr;
    for (auto &b : it->second) { if (r < b.w) { pick = &b; break; } r -= b.w; }
    int c = T.child(tn, it->first, pick->o);
    T.n[tn].rows[it->first][pick->o].first++;
    if (!W.n[pick->child].label.empty()) T.label[c] = W.n[pick->child].label;
    tn = c;
    wn = pick->child;
  }
}

// ---------- the swap rule: exact refinement ----------
struct Q { vector<int> cls; vector<char> unc; int iters; };
static string num(u64 x) { return to_string(x); }
static string lp(const string &s) { return num(s.size()) + ":" + s; }  // length prefix
static vector<pair<string, string>> channels(const string &o) {
  vector<pair<string, string>> r;
  size_t i = 0;
  while (i + 2 <= o.size()) {
    string tag = o.substr(i, 2);
    if (o[i + 1] == 1 && i + 4 <= o.size()) {
      size_t len = uint8_t(o[i + 2]) | (size_t(uint8_t(o[i + 3])) << 8);
      r.push_back({tag, o.substr(i + 4, len)});
      i += 4 + len;
    } else { r.push_back({tag, ""}); i += 2; }
  }
  return r;
}
// marginal=true is a control: compare each sense separately and lose the joint law.
static Q quotient(const Trie &T, int maxIter, bool marginal, const set<int> &drop) {
  int N = int(T.n.size());
  Q q;
  q.cls.assign(N, 0);
  q.unc.assign(N, 0);
  {
    map<string, int> in;
    for (int h = 0; h < N; h++) {
      string s;
      for (int a : T.n[h].menu) if (!drop.count(a)) s += char('0' + a);
      q.cls[h] = in.emplace(s, int(in.size())).first->second;
    }
  }
  int before = -1, it = 0;
  for (; maxIter < 0 || it < maxIter; it++) {
    map<string, int> in;
    vector<int> nc(N);
    for (int h = 0; h < N; h++) {
      string sig = num(q.cls[h]);
      for (int a : T.n[h].menu) {
        if (drop.count(a)) continue;
        sig += "|" + num(a);
        map<string, u64> e;
        u64 tot = 0;
        for (auto &[o, cc] : T.n[h].rows.at(a)) {
          if (!cc.first) continue;
          tot += cc.first;
          if (marginal) {
            for (auto &[tag, pay] : channels(o)) e[lp(tag) + lp(pay)] += cc.first;
            e["k" + num(q.cls[cc.second])] += cc.first;
          } else e[lp(o) + "k" + num(q.cls[cc.second])] += cc.first;
        }
        if (!tot) { sig += "U" + num(h); q.unc[h] = 1; continue; }  // no data: no certificate
        u64 g = 0;
        for (auto &kv : e) g = gcd(g, kv.second);
        for (auto &kv : e) sig += lp(kv.first) + "=" + num(kv.second / g);
      }
      nc[h] = in.emplace(sig, int(in.size())).first->second;
    }
    q.cls = nc;
    if (int(in.size()) == before) break;
    before = int(in.size());
  }
  q.iters = it;
  for (int h = N - 1; h >= 0; h--)  // children always have larger ids
    for (auto &[a, r] : T.n[h].rows)
      if (!drop.count(a))
        for (auto &kv : r) if (kv.second.first && q.unc[kv.second.second]) q.unc[h] = 1;
  return q;
}

// ---------- independent check: enumerate every action sequence forward ----------
struct Frac { u64 n, d; };
static bool traces(const Trie &T, int h, const vector<int> &seq, size_t i, u64 pn, u64 pd,
                   const string &tr, const set<int> &drop, map<string, Frac> &out) {
  string m = "m";
  for (int a : T.n[h].menu) if (!drop.count(a)) m += char('0' + a);
  if (i == seq.size() || m.size() == 1) { out[tr + lp(m) + "."] = {pn, pd}; return true; }
  int a = seq[i];
  if (drop.count(a) || !T.n[h].menu.count(a)) { out[tr + lp(m) + "x"] = {pn, pd}; return true; }
  u64 tot = 0;
  for (auto &kv : T.n[h].rows.at(a)) tot += kv.second.first;
  if (!tot) return false;  // unknown
  for (auto &[o, cc] : T.n[h].rows.at(a))
    if (cc.first && !traces(T, cc.second, seq, i + 1, pn * cc.first, pd * tot, tr + lp(m) + lp(o), drop, out))
      return false;
  return true;
}
static bool sameDist(const Trie &T, int u, int v, const vector<int> &seq, const set<int> &drop) {
  map<string, Frac> a, b;
  if (!traces(T, u, seq, 0, 1, 1, "", drop, a) || !traces(T, v, seq, 0, 1, 1, "", drop, b)) return false;
  if (a.size() != b.size()) return false;
  for (auto &[k, f] : a) {
    auto it = b.find(k);
    if (it == b.end() || u128(f.n) * it->second.d != u128(it->second.n) * f.d) return false;
  }
  return true;
}
static void allSeqs(int depth, vector<vector<int>> &out) {
  vector<vector<int>> cur = {{}};
  out = cur;
  for (int d = 0; d < depth; d++) {
    vector<vector<int>> nx;
    for (auto &s : cur)
      for (int a = 0; a < NACT; a++) { auto t = s; t.push_back(a); nx.push_back(t); }
    out.insert(out.end(), nx.begin(), nx.end());
    cur = nx;
  }
}
static int depthOf(const Trie &T, int h) {
  int d = 0;
  for (auto &[a, r] : T.n[h].rows) for (auto &kv : r) d = max(d, 1 + depthOf(T, kv.second.second));
  return d;
}
// returns number of disagreements between refinement and brute force (0 = pass)
static int verify(const Trie &T, const Q &q, const set<int> &drop) {
  vector<vector<int>> seqs;
  allSeqs(depthOf(T, 0), seqs);
  int bad = 0, N = int(T.n.size());
  for (int u = 0; u < N; u++)
    for (int v = u + 1; v < N; v++) {
      bool eq = true;
      for (auto &s : seqs) if (!sameDist(T, u, v, s, drop)) { eq = false; break; }
      if (eq != (q.cls[u] == q.cls[v])) bad++;
      if (q.cls[u] == q.cls[v])  // closure: [h] -> [he] is well defined
        for (auto &[a, r] : T.n[u].rows) {
          if (drop.count(a) || !T.n[v].rows.count(a)) continue;
          for (auto &[o, cc] : r) {
            auto it = T.n[v].rows.at(a).find(o);
            if (cc.first && it != T.n[v].rows.at(a).end() && it->second.first &&
                q.cls[cc.second] != q.cls[it->second.second]) bad++;
          }
        }
    }
  return bad;
}
static string shortestTest(const Trie &T, int u, int v, const set<int> &drop) {
  vector<vector<int>> seqs;
  allSeqs(depthOf(T, 0), seqs);
  for (auto &s : seqs)
    if (!sameDist(T, u, v, s, drop)) {
      string r;
      for (int a : s) r += string(r.empty() ? "" : " then ") + ACTN[a];
      return r.empty() ? "(readout)" : r;
    }
  return "none";
}

// ---------- reporting ----------
static string partition(const Trie &T, const vector<int> &cls, const vector<char> &unc) {
  vector<pair<int, string>> items;  // label order
  for (auto &[node, l] : T.label) items.push_back({node, l});
  sort(items.begin(), items.end(), [](auto &x, auto &y) { return x.second < y.second; });
  vector<int> seen;
  string out;
  for (auto &[nd, l] : items) {
    if (find(seen.begin(), seen.end(), cls[nd]) != seen.end()) continue;
    seen.push_back(cls[nd]);
    string g;
    for (auto &[nd2, l2] : items)
      if (cls[nd2] == cls[nd]) g += string(g.empty() ? "" : ",") + l2 + (unc[nd2] ? "?" : "");
    out += string(out.empty() ? "" : " ") + "{" + g + "}";
  }
  return out;
}
static int fails = 0, rows_ = 0;
static void row(const string &name, const string &got, const string &want, const string &note) {
  bool ok = got == want;
  if (!ok) fails++;
  rows_++;
  printf("| %s | %s | %s | %s |\n", name.c_str(), got.c_str(), ok ? "yes" : ("NO, wanted " + want).c_str(), note.c_str());
}
static int nodeOf(const Trie &T, const string &l) {
  for (auto &[n, s] : T.label) if (s == l) return n;
  return -1;
}
static Trie complete(const vector<Spec> &specs) {
  World W;
  for (auto &s : specs) addHistory(W, s);
  Trie T;
  copyWorld(W, 0, T, 0);
  return T;
}
static void exact(const string &name, const Trie &T, const string &want, const set<int> &drop = {},
                  const string &extra = "") {
  Q q = quotient(T, -1, false, drop);
  int bad = verify(T, q, drop);
  if (bad) fails++;
  row(name, partition(T, q.cls, q.unc), want,
      "check " + string(bad ? "FAILED" : "ok") + ", " + num(q.iters) + " rounds" + extra);
}
static void control(const string &name, const Trie &T, int iters, bool marginal, const string &want,
                    const string &note) {
  Q q = quotient(T, iters, marginal, {});
  row(name, partition(T, q.cls, q.unc), want, note);
}

int main() {
  Spec A{"A", 1, Q1, OPENS}, B{"B", 1, Q2, OPENS}, C{"C", 0, Q1, SHUT};
  puts("## Complete tables (exact)\n");
  puts("| Case | States found | As expected | Notes |\n|---|---|---|---|");
  Trie base = complete({A, B, C});
  exact("1 Door: click vs silence, two wordings", base, "{A,B} {C}", {},
        ", A vs C first differ on: " + shortestTest(base, nodeOf(base, "A"), nodeOf(base, "C"), {}));
  Spec Aq = A, Bq = B, Cq = C;
  Aq.quote = Bq.quote = Cq.quote = true;
  Trie quoted = complete({Aq, Bq, Cq});
  exact("2 Add a request to read the wording back", quoted, "{A} {B} {C}", {},
        ", A vs B first differ on: " + shortestTest(quoted, nodeOf(quoted, "A"), nodeOf(quoted, "B"), {}));
  exact("3 Remove that request again (same memory)", quoted, "{A,B} {C}", {QUOTE},
        ", A and B keep separate counts: " + string(nodeOf(quoted, "A") != nodeOf(quoted, "B") ? "yes" : "no"));
  Spec D{"D", -1, Q1, {{1, 2, 2}, {1, 1, 3}}}, E{"E", -1, Q2, SHUT};
  exact("4 Microphone missing (D: 50/50, E: like C)", complete({A, B, C, D, E}), "{A,B} {C,E} {D}");
  Spec F{"F", 1, "Open?", {{1, 2, 2}, {3, 1, 3}}}, G{"G", 1, "Does it open?", {{3, 2, 2}, {1, 1, 3}}},
      G2{"G2", 1, "Opens?", {{6, 2, 2}, {2, 1, 3}}};
  exact("5 Same outcomes, different odds (1:3, 3:1, 6:2)", complete({F, G, G2}), "{F} {G,G2}");
  Spec H{"H", 1, "Will it open, H?", {}};
  exact("6 No data for pulling (H)", complete({A, B, H}), "{A,B} {H?}");
  Spec J{"J", 1, "J?", {{1, 2, 2}, {1, 1, 3}}}, K{"K", 1, "K?", {{1, 2, 3}, {1, 1, 2}}};
  Trie jk = complete({J, K});
  exact("7 Same per-sense odds, different joint law", jk, "{J} {K}");
  Spec A3 = A, B3 = B, C3 = C;
  A3.knock = {{1, 1}};
  B3.knock = {{1, 3}};
  C3.knock = {{1, 1}};
  Trie deep = complete({A3, B3, C3});
  exact("8 A and B differ only at the third step", deep, "{A} {B} {C}", {},
        ", A vs B first differ on: " + shortestTest(deep, nodeOf(deep, "A"), nodeOf(deep, "B"), {}));

  puts("\n## Controls\n");
  puts("| Control | States found | As expected | What it shows |\n|---|---|---|---|");
  {
    Q q = quotient(base, -1, false, {});
    vector<int> raw(q.cls.size());
    iota(raw.begin(), raw.end(), 0);
    row("Group by exact observed bytes", partition(base, raw, q.unc), "{A} {B} {C}",
        "appearance alone never finds A=B");
  }
  control("Current readout only, no future test", base, 0, false, "{A,B,C}", "misses the click");
  control("Look one step ahead only", base, 1, false, "{A,B,C}", "pressing alone shows nothing");
  control("Case 8 with two steps of lookahead", deep, 2, false, "{A,B} {C}", "the third step is needed");
  control("Case 7 comparing each sense separately", jk, -1, true, "{J,K}", "the joint law is needed");
  Spec As{"A", 1, Q1, SHUT}, Bs{"B", 1, Q2, OPENS}, Cs{"C", 0, Q1, SHUT};
  exact("Consequences follow the wording, not the click", complete({As, Bs, Cs}), "{A,C} {B}");
  {
    // the independent check must catch a wrong answer: force C into A's state
    Q q = quotient(base, -1, false, {});
    int a = q.cls[nodeOf(base, "A")], c = q.cls[nodeOf(base, "C")];
    for (int &k : q.cls) if (k == c) k = a;
    int bad = verify(base, q, {});
    row("Checker given a wrong answer (C merged into A)", bad ? "rejected" : "accepted", "rejected",
        num(bad) + " disagreements found");
  }

  puts("\n## Learning from sampled episodes\n");
  puts("Each episode starts with A, B or C at random, then takes random legal actions. `?` marks a history"
       " with an action never yet tried there, so no state is certified.\n");
  puts("| World | Episodes | States found | Check |\n|---|---|---|---|");
  string sampledDoor, sampledLate;
  {
    World W;
    for (auto &s : {A, B, C}) addHistory(W, s);
    Trie T;
    int done = 0;
    for (int stop : {1, 3, 10, 30, 100, 1000}) {
      while (done < stop) { episode(W, T); done++; }
      Q q = quotient(T, -1, false, {});
      int bad = verify(T, q, {});
      if (bad) fails++;
      printf("| Door | %d | %s | %s |\n", done, partition(T, q.cls, q.unc).c_str(), bad ? "FAILED" : "ok");
      if (stop == 1000) sampledDoor = partition(T, q.cls, q.unc);
    }
  }
  {
    // late counterexample: B's knock rarely sounds different (1 in 64)
    Spec A4 = A, B4 = B, C4 = C;
    A4.knock = {{1, 1}};
    B4.knock = {{63, 1}, {1, 3}};
    C4.knock = {{1, 1}};
    World W;
    for (auto &s : {A4, B4, C4}) addHistory(W, s);
    Trie T;
    string last;
    for (int e = 1; e <= 20000; e++) {
      episode(W, T);
      if (e % 25 && e > 25) continue;
      Q q = quotient(T, -1, false, {});
      string p = partition(T, q.cls, q.unc);
      if (p != last) {
        int bad = verify(T, q, {});
        if (bad) fails++;
        printf("| Rare late difference | %d | %s | %s |\n", e, p.c_str(), bad ? "FAILED" : "ok");
        last = p;
      }
    }
    sampledLate = last;
  }
  puts("\n| Sampled result | States found | As expected | Notes |\n|---|---|---|---|");
  row("Door world after 1,000 episodes", sampledDoor, "{A,B} {C}", "learned from observations only");
  row("Rare late difference after 20,000 episodes", sampledLate, "{A} {B} {C}", "provisional A=B split when evidence arrived");
  printf("\n%d of %d expectations held. %s\n", rows_ - min(fails, rows_), rows_, fails ? "SOME CHECKS FAILED" : "All independent checks passed.");
  return fails ? 1 : 0;
}

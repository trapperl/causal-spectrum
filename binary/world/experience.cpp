// Create observations only. No learner, labels from an expert, or private assets.
//   ./experience OUT TEXT [PICTURES|- [NAV|- [STARTS [SEED]]]]
// OUT "-" streams binary bytes to stdout. Diagnostics go to stderr. Use only
// training inputs. This is one possible wire format, not a required tokenizer.
// Rig::push/camera/sound are the existing external floating-point simulator.
// All packing, sampling of commands and board operations below use integers.
#include "../v1/chess.h"
#include "sensors.h"
#include <array>
#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace v1;
using sensors::sense;
void put(std::ostream& out, int b) { out.put(static_cast<char>(uint8_t(b))); }
template<size_t N> void emit(std::ostream& out, const std::array<uint8_t,N>& bytes) {
    out.write(reinterpret_cast<const char*>(bytes.data()), N);
}

// P observation, then p action observation. 0 rest, 1/2 shoulder L/R,
// 3/4 elbow L/R. Reserve the transition after the initial commands 1,4,2
// for a query. Leading rests leave a resting rig at rest, so exclude them too.
void episode(std::ostream& out, Rng& controls, Rng& noise) {
    Rig r;
    put(out,'P');
    emit(out,sense(r,noise));
    int prefix = 0;
    for (int t = 0; t < 15; ++t) {
        int a = controls.below(5);
        while (prefix == 2 && a == 2) a = controls.below(5);
        if (prefix == 0 && a != 0) prefix = a == 1 ? 1 : -1;
        else if (prefix == 1) prefix = a == 4 ? 2 : -1;
        else if (prefix == 2) prefix = -1;
        put(out,'p');
        put(out,a);
        r.push(a);
        emit(out,sense(r,noise));
    }
}

void held_back() {
    Rig r;
    Rng noise(97131);
    std::ostringstream prefix;
    put(prefix,'P');
    emit(prefix,sense(r,noise));
    for (int a : {1,4}) {
        put(prefix,'p');
        put(prefix,a);
        r.push(a);
        emit(prefix,sense(r,noise));
    }
    put(prefix,'p');
    const char* hex = "0123456789abcdef";
    std::cerr << "Probe prefix (before action): ";
    for (uint8_t b : prefix.str()) std::cerr << hex[b/16] << hex[b%16];
    std::cerr << "\nNext observed shoulder x in quarter pixels, by appended action:";
    for (int a = 0; a < 5; ++a) {
        auto branch = r;
        auto mic = noise;
        branch.push(a);
        std::cerr << " 0" << a << "=" << int(sense(branch,mic)[0]);
    }
    std::cerr << " (02 withheld from this start)\n";
}

// C initial observation, then c source destination promotion observation.
// a1..h8 in rank order, White positive, Black negative in two's complement.
// Followed by Black-to-move, castling rights, en-passant square + 1 and
// halfmove clock. Generate a sequence of legal plies, never score positions.
void board(std::ostream& out, const Board& p) {
    for (int b : p.b) put(out,b);
    for (int v : {int(p.turn < 0), p.rights, p.ep+1, p.half}) put(out,v);
}

void game(std::ostream& out, Rng& choices) {
    const auto& rules = Rules::get();
    auto p = rules.start();
    put(out,'C');
    board(out,p);
    std::vector<std::pair<int,Board>> moves;
    std::vector<uint64_t> seen;
    for (int t = 0; t < 48; ++t) {
        if (rules.bare(p) || std::count(seen.begin(),seen.end(),p.key) >= 2) break;
        seen.push_back(p.key);
        rules.moves(p,moves);
        if (moves.empty()) break;
        const auto& [a,q] = moves[choices.below(int(moves.size()))];
        put(out,'c');
        put(out,a&63);
        put(out,(a>>6)&63);
        put(out,a>>12);
        board(out,q);
        p = q;
    }
}

struct Source {
    std::ifstream f;
    explicit Source(const std::string& path) {
        if (path == "-") return;
        f.open(path,std::ios::binary);
        if (!f) throw std::runtime_error("cannot open input " + path);
        f.exceptions(std::ios::badbit);
    }
    bool more() { return f.is_open() && f.peek() != std::char_traits<char>::eof(); }
    template<size_t N> std::array<uint8_t,N> record() {
        std::array<uint8_t,N> b;
        if (!f.read(reinterpret_cast<char*>(b.data()),N))
            throw std::runtime_error("input ends in a partial record");
        return b;
    }
};

template<class T> T number(const std::string& s) {
    T n{};
    auto result=std::from_chars(s.data(),s.data()+s.size(),n);
    if (result.ec!=std::errc() || result.ptr!=s.data()+s.size())
        throw std::invalid_argument("expected an unsigned decimal integer");
    return n;
}

void mix(std::ostream& out, Source& text, Source& pics, Source& nav,
         uint32_t starts, uint64_t seed) {
    Rng controls(seed), noise(seed+1), moves(seed+2);
    // Preserve the original one-chunk schedule for the 120-start example.
    // Otherwise spread all literal chunks across the requested starts once.
    uint64_t chunks=0, remainder=0;
    if (starts && starts!=120 && text.f.is_open()) {
        text.f.seekg(0,std::ios::end);
        std::streamoff size=text.f.tellg();
        text.f.seekg(0);
        if (size<0 || !text.f) throw std::runtime_error("cannot measure text input");
        chunks=(uint64_t(size)+127)/128;
    }
    for (uint64_t i=0; i<starts || text.more() || pics.more() || nav.more(); ++i) {
        if (i<starts) episode(out,controls,noise);
        if (i<starts && i%10==0) game(out,moves);
        uint64_t due=1;
        if (i<starts && starts!=120) {
            remainder+=chunks;
            due=remainder/starts;
            remainder%=starts;
        }
        for (uint64_t t=0; t<due && text.more(); ++t) { // T count and literal bytes, including NULs.
            char data[128];
            text.f.read(data,sizeof data);
            auto n = text.f.gcount();
            put(out,'T');
            put(out,int(n));
            out.write(data,n);
        }
        if (pics.more()) { // I then a supplied name and 32x32 original pixels.
            auto image = pics.record<1025>();
            put(out,'I');
            emit(out,image);
        }
        if (nav.more()) { // N reset then n per V1 shot. Omit IDs and trial metadata.
            auto h = nav.record<6>();
            put(out,'N');
            for (int t = 0; t < h[5]; ++t) {
                auto shot = nav.record<62>(); // time LE16, two flags, 40 sensors, 18 plan bytes
                put(out,'n');
                emit(out,shot);
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 7)
        throw std::invalid_argument("usage: experience OUT TEXT [PICTURES|- [NAV|- [STARTS [SEED]]]]");
    uint32_t starts=argc>5 ? number<uint32_t>(argv[5]) : 120;
    uint64_t seed=argc>6 ? number<uint64_t>(argv[6]) : 117;
    std::string path(argv[1]);
    for (int i = 2; i < argc && i < 5; ++i)
        if (path != "-" && path == argv[i]) throw std::invalid_argument("output must be separate");
    Source text(argv[2]), pics(argc > 3 ? argv[3] : "-"), nav(argc > 4 ? argv[4] : "-");
    std::ofstream file;
    if (path != "-") {
        file.open(path,std::ios::binary);
        if (!file) throw std::runtime_error("cannot open output");
    }
    std::ostream& out = file.is_open() ? file : std::cout;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    mix(out,text,pics,nav,starts,seed);
    out.flush();
    if (file.is_open()) file.close();
    held_back();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

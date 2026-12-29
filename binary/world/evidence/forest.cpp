// 166 forest control. Binary pipes carry only the saved Partition, 40 bytes
// per emission, one training class (fit only), and five raw votes (predict).
#include "../partition.h"
#include <iostream>

using world::Partition;
constexpr unsigned fields = 40;
static_assert(Partition::trees == 24 && Partition::classes == 5 &&
              Partition::scale == 65536 && Partition::width >= fields);

static Partition::X observation() {
    Partition::X x{};
    if (!std::cin.read(reinterpret_cast<char*>(x.data()), fields))
        throw std::runtime_error("short observation");
    return x;
}

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    const std::string mode = argc == 2 ? argv[1] : "";
    Partition model;
    if (mode == "predict") {
        model = Partition::load(std::cin, fields);
        if (model.empty()) throw std::runtime_error("empty forest");
    } else if (mode != "fit") {
        throw std::runtime_error("expected fit or predict");
    }
    auto n = world::read<uint32_t>(std::cin);
    if (n > 150000) throw std::runtime_error("too many rows");
    if (mode == "fit") {
        std::vector<Partition::Example> rows;
        rows.reserve(n);
        for (unsigned i = 0; i < n; ++i) {
            auto x = observation();
            auto y = world::read<uint8_t>(std::cin);
            if (y >= Partition::classes) throw std::runtime_error("bad class");
            rows.push_back({x, y});
        }
        model.fit(rows, fields);
        model.save(std::cout);
    } else {
        for (unsigned i = 0; i < n; ++i)
            for (auto v : model.predict(observation()))
                world::write(std::cout, v);
    }
    if (std::cin.peek() != EOF || std::cin.bad() || !std::cout.flush())
        throw std::runtime_error("bad stream");
    return 0;
} catch (const std::exception&) {
    std::cerr << "166 forest failed\n";
    return 1;
}

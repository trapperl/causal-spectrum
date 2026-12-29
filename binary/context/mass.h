#pragma once

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctx {

// Nonnegative path weights, in base 2^32, least significant word first.
// Zero has no words. A transition needs only a scalar multiply and add.
class Mass {
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    std::vector<Word> words;

    void trim() {
        while (!words.empty() && !words.back()) words.pop_back();
    }

public:
    Mass(Wide x = 0) {
        if (x) words.push_back(Word(x));
        if (x >> 32) words.push_back(Word(x >> 32));
    }
    bool zero() const { return words.empty(); }
    friend bool operator==(const Mass& a, const Mass& b) { return a.words == b.words; }
    friend bool operator<(const Mass& a, const Mass& b) {
        if (a.words.size() != b.words.size()) return a.words.size() < b.words.size();
        return std::lexicographical_compare(a.words.rbegin(), a.words.rend(),
                                            b.words.rbegin(), b.words.rend());
    }

    void add(const Mass& value, Word multiplier = 1) {
        if (!multiplier || value.zero()) return;
        const auto n = value.words.size();
        if (words.size() < n) words.resize(n);
        Wide carry = 0;
        std::size_t i = 0;
        for (; i < n; ++i) {
            // Read both before writing in case value is *this. Sum <= 2^64-1.
            Wide v = Wide(value.words[i]) * multiplier + words[i] + carry;
            words[i] = Word(v);
            carry = v >> 32;
        }
        for (; carry && i < words.size(); ++i) {
            carry += words[i];
            words[i] = Word(carry);
            carry >>= 32;
        }
        if (carry) words.push_back(Word(carry));
    }

    // Product of a forward and a backward message at one position.
    Mass operator*(const Mass& other) const {
        Mass product;
        if (zero() || other.zero()) return product;
        product.words.resize(words.size() + other.words.size());
        for (std::size_t i = 0; i < words.size(); ++i) {
            Wide carry = 0;
            for (std::size_t j = 0; j < other.words.size(); ++j) {
                Wide v = Wide(words[i]) * other.words[j] + product.words[i + j] + carry;
                product.words[i + j] = Word(v);
                carry = v >> 32;
            }
            product.words[i + other.words.size()] = Word(carry);
        }
        product.trim();
        return product;
    }

    Mass& operator-=(const Mass& value) {
        if (*this < value) throw std::underflow_error("negative mass");
        Wide borrow = 0;
        for (std::size_t i = 0; i < value.words.size() || borrow; ++i) {
            Wide sub = borrow + (i < value.words.size() ? value.words[i] : 0);
            borrow = words[i] < sub;
            words[i] = Word(words[i] - sub);
        }
        trim();
        return *this;
    }

    std::string decimal() const {
        if (zero()) return "0";
        Mass q = *this;
        std::string digits;
        while (!q.zero()) {
            Wide rem = 0;
            for (auto it = q.words.rbegin(); it != q.words.rend(); ++it) {
                Wide v = (rem << 32) | *it;
                *it = Word(v / 1000000000);
                rem = v % 1000000000;
            }
            q.trim();
            auto chunk = std::to_string(rem);
            digits.append(chunk.rbegin(), chunk.rend());
            if (!q.zero()) digits.append(9 - chunk.size(), '0');
        }
        std::reverse(digits.begin(), digits.end());
        return digits;
    }

    static Mass below(const Mass& bound, std::mt19937_64& rng) {
        if (bound.zero()) throw std::invalid_argument("empty mass range");
        // Mask unused high bits, then reject the excess to avoid modulo bias.
        Word mask = bound.words.back();
        for (int shift = 1; shift < 32; shift *= 2) mask |= mask >> shift;
        Mass x;
        do {
            x.words.resize(bound.words.size());
            for (std::size_t i = 0; i < x.words.size(); i += 2) {
                Wide bits = rng();
                x.words[i] = Word(bits);
                if (i + 1 < x.words.size()) x.words[i + 1] = Word(bits >> 32);
            }
            x.words.back() &= mask;
            x.trim();
        } while (!(x < bound));
        return x;
    }
};

}  // namespace ctx

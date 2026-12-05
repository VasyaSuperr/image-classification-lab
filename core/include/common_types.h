// спільні псевдоніми типів і допоміжні функції для всіх модулів ядра
#pragma once
#include <algorithm>
#include <cstddef>
#include <ranges>
#include <vector>

using Index = std::size_t;
using FloatVec = std::vector<float>;
using IndexVec = std::vector<Index>;

template <class T>
constexpr Index AsIndex(T value) { return static_cast<Index>(value); }

template <class T>
constexpr float AsFloat(T value) { return static_cast<float>(value); }

// індекси 0, 1, ..., n - 1 для циклів по розміру
template <class N>
constexpr auto Indices(N n) { return std::views::iota(Index{0}, AsIndex(n)); }

// те саме для цілих лічильників; від'ємна межа дає порожній діапазон
template <class N>
constexpr auto Steps(N n) { return std::views::iota(0, std::max(0, static_cast<int>(n))); }

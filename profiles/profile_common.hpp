#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <meta>

template <size_t N>
struct FixedString
{
    char data[N]{};
    constexpr FixedString() = default;
    consteval FixedString(const char (&str)[N]) { std::copy_n(str, N, data); }
    consteval FixedString(std::string_view sv)
    {
        for (size_t i = 0; i < N - 1; ++i)
            data[i] = sv[i];
        data[N - 1] = '\0';
    }
    constexpr std::string_view view() const noexcept { return {data, N - 1}; }
};

template <size_t N, size_t M>
consteval auto operator+(FixedString<N> a, const char (&b)[M])
{
    FixedString<N + M - 1> out{};
    std::copy_n(a.data, N - 1, out.data);
    std::copy_n(b, M, out.data + N - 1);
    return out;
}

template <FixedString Name, typename Obj>
consteval auto make_reflected_label()
{
    constexpr std::string_view type_sv = std::meta::display_string_of(std::meta::remove_cvref(^^Obj));
    constexpr std::string_view name_sv = Name.view();
    constexpr size_t total = type_sv.size() + 2 + name_sv.size() + 1;

    FixedString<total> out{};
    size_t pos = 0;
    for (char c : type_sv) out.data[pos++] = c;
    out.data[pos++] = ':';
    out.data[pos++] = ':';
    for (char c : name_sv) out.data[pos++] = c;
    out.data[pos]   = '\0';
    return out;
}

// 1. Auto-reflected label: emits "<ReflectedType>::<Name>" as the first FixedString
template <FixedString Name, typename Obj, typename Fn, FixedString Label = make_reflected_label<Name, Obj>()>
[[gnu::noipa, gnu::noinline]] decltype(auto) trace_run(Obj &&obj, Fn &&fn)
{
    asm volatile("" : : "p"(Label.data));
    return std::forward<Fn>(fn)(std::forward<Obj>(obj));
}

// 2. Explicit label overload (when no target object is passed)
template <FixedString Name, typename Fn>
[[gnu::noipa, gnu::noinline]] decltype(auto) trace_run(Fn &&fn)
{
    asm volatile("" : : "p"(Name.data));
    return std::forward<Fn>(fn)();
}


struct NonSimdVal
{
    uint64_t a{};
    uint64_t b{};
    auto operator<=>(const NonSimdVal &) const = default;
};

struct QuoteData32
{
    uint32_t qty;
    bool operator==(const QuoteData32 &) const = default;
    static QuoteData32 make(uint32_t seed) noexcept { return {seed}; }
};

struct QuoteData64
{
    uint32_t qty;
    uint32_t order_count;
    bool operator==(const QuoteData64 &) const = default;
    static QuoteData64 make(uint32_t seed) noexcept { return {seed, 1 + (seed % 9)}; }
};

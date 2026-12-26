#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <meta>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

template <class... Ts>
struct Overloaded : Ts...
{
    using Ts::operator()...;
};

template <typename T, template <typename...> typename Tmpl>
concept is_template = decltype(Overloaded
{
    []<typename... U>(const Tmpl<U...> &) { return std::true_type{}; },
    [](const auto &) { return std::false_type{}; },
}(std::declval<T>()))::value;


template <std::unsigned_integral T>
constexpr T align_up(T value, T alignment) noexcept
{
    return (value + alignment - 1) & ~(alignment - 1);
}

consteval std::string member_name(unsigned idx)
{
    char buf[16] = {'m'};
    auto [ptr, _] = std::to_chars(buf + 1, buf + sizeof(buf), idx);
    return std::string(buf, ptr);
}

template <typename... Ts>
struct StructTuple
{
    struct Type;
    consteval
    {
        unsigned i = 0;
        std::meta::define_aggregate(^^Type, 
        {
            std::meta::data_member_spec(^^Ts, {.name = member_name(i++), .alignment = {}, .bit_width = {}, .no_unique_address = false})...
        });
    }

    static constexpr auto OFFSETS = []() consteval
    {
        auto members = std::meta::nonstatic_data_members_of(^^Type, std::meta::access_context::unchecked());
        std::array<size_t, sizeof...(Ts)> offsets{};
        for (size_t i = 0; i < sizeof...(Ts); ++i)
            offsets[i] = std::meta::offset_of(members[i]).bytes;
        return offsets;
    }();
};

template <typename... Ts>
struct PackedStruct : StructTuple<Ts...>::Type {};

template <size_t I, typename Self>
    requires (I < std::meta::nonstatic_data_members_of(
        ^^typename std::remove_cvref_t<Self>::Type,
        std::meta::access_context::unchecked()).size())
constexpr auto &&get(Self &&s) noexcept
{
    constexpr auto mem = std::meta::nonstatic_data_members_of(
        ^^typename std::remove_cvref_t<Self>::Type,
        std::meta::access_context::unchecked())[I];
    return std::forward_like<Self>(s.[:mem:]);
}

template <typename T, typename Self>
constexpr auto &&get(Self &&s) noexcept
{
    constexpr size_t IDX = []() consteval
    {
        auto mems = std::meta::nonstatic_data_members_of(
            ^^typename std::remove_cvref_t<Self>::Type,
            std::meta::access_context::unchecked());
        for (size_t i = 0; i < mems.size(); ++i)
            if (std::meta::dealias(std::meta::type_of(mems[i])) == std::meta::dealias(^^T))
                return i;
        throw "Target type not found in PackedStruct";
    }();
    return get<IDX>(std::forward<Self>(s));
}

template <typename OnMatch>
consteval std::meta::info map_template_args(std::meta::info info, OnMatch &&on_match)
{
    if (!std::meta::has_template_arguments(info))
        return info;

    auto tmpl = std::meta::template_of(info);
    auto args = std::meta::template_arguments_of(info);

    if (auto replaced = on_match(tmpl, args))
        return *replaced;

    for (auto &arg : args)
        if (std::meta::is_type(arg))
            arg = map_template_args(arg, on_match);

    return std::meta::substitute(tmpl, args);
}

consteval std::optional<ptrdiff_t> field_offset(std::meta::info container, std::meta::info member)
{
    if (std::meta::parent_of(member) == container)
        return std::meta::offset_of(member).bytes;

    for (auto b : std::meta::bases_of(container, std::meta::access_context::unchecked()))
        if (auto sub = field_offset(std::meta::type_of(b), member))
            return std::meta::offset_of(b).bytes + *sub;

    return std::nullopt;
}
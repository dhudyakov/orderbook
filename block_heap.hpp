#pragma once


#include <functional>
#include <utility>
#include <bit>
#include <simd>
#include <span>
#include "avx512_ops.hpp"

template <
    IndexableKey KeyT,
    uint32_t MAX_ELEMS,
    typename Compare = std::less<>,
    KeyT EMPTY_KEY = std::bit_cast<KeyT>([] -> RawKeyOf<KeyT>
    {
        constexpr Compare c{};
        if constexpr (c(0, 1))
            return ~RawKeyOf<KeyT>{0};
        if constexpr (c(1, 0))
            return RawKeyOf<KeyT>{0};
    }())>
    requires (std::has_single_bit(MAX_ELEMS) && MAX_ELEMS >= std::simd::vec<RawKeyOf<KeyT>>::size())
class BlockHeap
{
    using RawKey = RawKeyOf<KeyT>;
    using KeyVec = std::simd::vec<RawKey>;
    
    static constexpr Compare comp{};
    static constexpr uint32_t B = KeyVec::size();
    static constexpr uint32_t ROOT_POS = B - 1;
    static constexpr uint32_t MAX_END_POS = ROOT_POS + MAX_ELEMS - 1;

    constexpr bool is_valid_end() const noexcept
    {
        return end_pos >= ROOT_POS - 1 && end_pos <= MAX_END_POS;
    }

    constexpr bool is_valid_pos(uint32_t pos) const noexcept
    {
        return pos >= ROOT_POS && pos <= end_pos;
    }

    static constexpr bool is_valid_key(const KeyT &entry) noexcept
    {
        return to_bits(entry) != to_bits(EMPTY_KEY);
    }


    alignas(64) KeyT heap[MAX_ELEMS + (2 * B)];
    uint32_t end_pos = ROOT_POS - 1;

    static constexpr uint32_t parent_of(uint32_t pos) 
    {
        [[assume(pos > ROOT_POS && pos <= MAX_END_POS)]];
        uint32_t parent = pos / B + (ROOT_POS - 1);
        [[assume(parent >= ROOT_POS && parent < pos)]];
        return parent;
    }

    static constexpr uint32_t first_child_of(uint32_t pos) 
    {
        [[assume(pos >= ROOT_POS && pos <= MAX_END_POS)]];
        uint32_t child = (pos - (ROOT_POS - 1)) * B;
        [[assume(child > pos && (child % B) == 0)]];
        return child;
    }


    bool is_better(const KeyT &a, const KeyT &b) const 
    {
        if constexpr (std::invocable<Compare, KeyT, KeyT>)
        {
            return comp(a, b);
        }
        else
        {
            return comp(to_bits(a), to_bits(b));
        }
    }

    void sift_up(uint32_t pos, KeyT entry, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        [[assume(is_valid_end() && is_valid_pos(pos) && is_valid_key(entry))]];
        while (pos > ROOT_POS)
        {
            uint32_t parent_pos = parent_of(pos);
            KeyT parent_entry = heap[parent_pos];
            if (!is_better(entry, parent_entry))
            {
                break;
            }
            heap[pos] = parent_entry;
            on_move(parent_entry, pos);
            pos = parent_pos;
        }
        heap[pos] = entry;
        on_move(entry, pos);
    }

    void sift_down(uint32_t pos, KeyT entry, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        [[assume(is_valid_end() && is_valid_pos(pos) && is_valid_key(entry))]];
        while (true)
        {
            uint32_t first_child = first_child_of(pos);
            if (first_child > end_pos)
            {
                break;
            }

            [[assume(first_child + B <= MAX_ELEMS + (2 * B) && (first_child % B) == 0)]];
            auto children = std::simd::unchecked_load<KeyVec>(
                std::span<const RawKey, B>(reinterpret_cast<const RawKey *>(&heap[first_child]), B),
                std::simd::flag_aligned);
            
            RawKey best_raw = [&]()  -> RawKey
            {
                if constexpr (sizeof(RawKey) == 8)
                {
                    __m512i vchild = std::bit_cast<__m512i>(children);
                    if constexpr (comp(0, 1))
                        return _mm512_reduce_min_epu64(vchild);
                    if constexpr (comp(1, 0))
                        return _mm512_reduce_max_epu64(vchild);
                }
                else if constexpr (sizeof(RawKey) == 4)
                {
                    __m512i vchild = std::bit_cast<__m512i>(children);
                    if constexpr (comp(0, 1))
                        return _mm512_reduce_min_epu32(vchild);
                    if constexpr (comp(1, 0))
                        return _mm512_reduce_max_epu32(vchild);
                }
                else
                {
                    if constexpr (comp(0, 1))
                        return std::simd::reduce_min(children);
                    if constexpr (comp(1, 0))
                        return std::simd::reduce_max(children);
                }
            }();
            KeyT best_child = std::bit_cast<KeyT>(best_raw);

            if (!is_better(best_child, entry))
                break;


            auto eq_mask = to_bits(children == KeyVec(best_raw));
            [[assume(eq_mask != 0)]];

            heap[pos] = best_child;
            on_move(best_child, pos);
            pos = first_child + std::countr_zero(eq_mask);
            [[assume(is_valid_pos(pos))]];
        }
        heap[pos] = entry;
        on_move(entry, pos);
    }

public:
    BlockHeap() 
    {
        for (uint32_t i = 0; i < MAX_ELEMS + (2 * B); ++i)
        {
            heap[i] = EMPTY_KEY;
        }
    }

    bool empty() const  
    { 
        [[assume(is_valid_end())]]; 
        return end_pos < ROOT_POS; 
    }

    uint32_t size() const  
    { 
        [[assume(is_valid_end())]]; 
        return end_pos - (ROOT_POS - 1); 
    }

    KeyT peek() const  
    { 
        [[assume(!empty())]]; 
        return heap[ROOT_POS]; 
    }

    KeyT at(uint32_t pos) const  
    { 
        [[assume(is_valid_end() && is_valid_pos(pos))]]; 
        return heap[pos]; 
    }

    static constexpr uint32_t root_pos() noexcept { return ROOT_POS; }
    static constexpr uint32_t branching_factor() noexcept { return B; }

    void push(KeyT entry, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        [[assume(is_valid_end() && end_pos < MAX_END_POS && is_valid_key(entry))]];
        sift_up(++end_pos, entry, std::forward<decltype(on_move)>(on_move));
    }

    void push_front(KeyT entry, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        [[assume(is_valid_end() && end_pos < MAX_END_POS && is_valid_key(entry))]];
        if (empty())
        {
            end_pos = ROOT_POS;
            heap[ROOT_POS] = entry;
            on_move(entry, ROOT_POS);
            return;
        }
        [[assume(is_better(entry, heap[ROOT_POS]) || !is_better(heap[ROOT_POS], entry))]];
        KeyT old_root = heap[ROOT_POS];
        heap[ROOT_POS] = entry;
        on_move(entry, ROOT_POS);

        sift_up(++end_pos, old_root, std::forward<decltype(on_move)>(on_move));
    }

    KeyT pop(std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        [[assume(!empty())]];
        KeyT best_entry = heap[ROOT_POS];
        uint32_t last_pos = end_pos--;
        KeyT last_entry = heap[last_pos];
        heap[last_pos] = EMPTY_KEY;

        if (!empty())
        {
            sift_down(ROOT_POS, last_entry, std::forward<decltype(on_move)>(on_move));
        }
        on_move(best_entry, 0);
        return best_entry;
    }

    void remove(uint32_t pos, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        [[assume(!empty() && is_valid_pos(pos))]];
        KeyT removed_entry = heap[pos];
        uint32_t last_pos = end_pos--;
        KeyT last_entry = heap[last_pos];
        heap[last_pos] = EMPTY_KEY;

        on_move(removed_entry, 0);
        if (pos == last_pos)
        {
            return;
        }

        if (pos > ROOT_POS && is_better(last_entry, heap[parent_of(pos)]))
        {
            sift_up(pos, last_entry, std::forward<decltype(on_move)>(on_move));
        }
        else
        {
            sift_down(pos, last_entry, std::forward<decltype(on_move)>(on_move));
        }
    }
};

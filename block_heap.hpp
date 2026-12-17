#pragma once


#include <functional>
#include <utility>
#include <bit>
#include <simd>
#include <span>
#include "avx512_ops.hpp"

template <IndexableKey KeyT, uint32_t MAX_ELEMS, typename Compare = std::less<>>
    requires((MAX_ELEMS & (MAX_ELEMS - 1)) == 0 && MAX_ELEMS >= std::simd::vec<RawKeyOf<KeyT>>::size())
class BlockHeap
{
    using RawKey = RawKeyOf<KeyT>;
    using KeyVec = std::simd::vec<RawKey>;
    
    static constexpr Compare comp{};
    static constexpr uint32_t B = KeyVec::size();
    static constexpr uint32_t ROOT_POS = B - 1;
    static constexpr KeyT EMPTY_KEY = std::bit_cast<KeyT>([] -> RawKey
    {
        if constexpr (comp(0, 1))
            return ~RawKey{0};
        if constexpr (comp(1, 0))
            return  RawKey{0};
    }());

    alignas(64) KeyT heap[MAX_ELEMS + (2 * B)];
    uint32_t end_pos = ROOT_POS - 1;

    static constexpr uint32_t parent_of(uint32_t pos) 
    {
        return pos / B + (ROOT_POS - 1);
    }

    static constexpr uint32_t first_child_of(uint32_t pos) 
    {
        return (pos - (ROOT_POS - 1)) * B;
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
        while (true)
        {
            uint32_t first_child = first_child_of(pos);
            if (first_child > end_pos)
            {
                break;
            }

            auto children = std::simd::unchecked_load<KeyVec>(std::span<const RawKey, B>(reinterpret_cast<const RawKey *>(&heap[first_child]), B), std::simd::flag_aligned);
            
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

    bool empty() const  { return end_pos < ROOT_POS; }
    uint32_t size() const  { return end_pos - (ROOT_POS - 1); }
    KeyT peek() const  { return heap[ROOT_POS]; }
    KeyT at(uint32_t pos) const  { return heap[pos]; }

    static constexpr uint32_t root_pos()  { return ROOT_POS; }
    static constexpr uint32_t branching_factor()  { return B; }

    void push(KeyT entry, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        sift_up(++end_pos, entry, std::forward<decltype(on_move)>(on_move));
    }

    void push_front(KeyT entry, std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
        if (empty())
        {
            end_pos = ROOT_POS;
            heap[ROOT_POS] = entry;
            on_move(entry, ROOT_POS);
            return;
        }
        KeyT old_root = heap[ROOT_POS];
        heap[ROOT_POS] = entry;
        on_move(entry, ROOT_POS);

        sift_up(++end_pos, old_root, std::forward<decltype(on_move)>(on_move));
    }

    KeyT pop(std::invocable<KeyT, uint32_t> auto &&on_move) 
    {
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

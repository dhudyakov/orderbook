#if defined(PROFILE)
#include "profiles/profile_hash_map.hpp"
#include "profiles/profile_masked_array.hpp"
#include "profiles/profile_slab.hpp"
#include "profiles/profile_block_heap.hpp"
#include "profiles/profile_spill_book.hpp"
#endif

#if defined(TEST)
#include "tests/test_block_heap.hpp"
#include "tests/test_hash_map.hpp"
#include "tests/test_slab.hpp"
#include "tests/test_masked_array.hpp"
#include "tests/test_spill_book.hpp"
#include "tests/test_book.hpp"
// #include "tests/test_builders.hpp"
// #include "tests/test_composite_book.hpp"
#endif

int main()
{
#if defined(PROFILE)
    // profile_hash();
    // profile_masked_array();
    // profile_slab();
    // profile_block_heap();
    profile_spill_book();
#endif

#if defined(TEST)
    // test_slab();
    // test_block_heap();
    // test_hash_group_simd();
    // test_hash_map();
    // test_masked_array();
    test_spill_book();
    test_book();
    // test_builders();
    // test_composite_book();
#endif

    return 0;
}

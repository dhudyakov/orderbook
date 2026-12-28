#include "block_heap.hpp"
#include "hash_map.hpp"
#include "spill_book.hpp"
#include "book.hpp"
#include "object_pool.hpp"
#include "level2_book_builder.hpp"
#include "level3_book_builder.hpp"


#include "tests/test_block_heap.hpp"
#include "tests/test_hash_map.hpp"
#include "tests/test_slab.hpp"
#include "tests/test_masked_array.hpp"
#include "tests/test_spill_book.hpp"
#include "tests/test_book.hpp"
#include "tests/test_builders.hpp"
#include "tests/test_composite_book.hpp"
#include "tests/mca_inspect.hpp"


int main()
{
    test_slab();
    test_block_heap();
    // test_hash_group_simd();
    test_hash_map();
    test_masked_array();
    test_spill_book();
    test_book();
    test_builders();
    test_composite_book();
    return 0;
}

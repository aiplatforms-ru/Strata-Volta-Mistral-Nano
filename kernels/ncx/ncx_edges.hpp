#pragma once
#include <algorithm>
#include <vector>

namespace ncx {
// Tekken control IDs only. p is the first row NOT represented in the snapshot.
// Keep the two newest slots for the prompt and the end of generation.
// Do not split at IMG_BREAK or any of the hundreds of repeated IMG markers.
class ServeEdges {
    std::vector<int> cuts;
public:
    ServeEdges(const std::vector<int>& ids, int used, int slots, int pre_tail) {
        const int n = (int)ids.size();
        const int limit = slots - 2;
        if (limit < 1) return;
        for (int p = n - 1; p > used && p >= 16 && (int)cuts.size() < limit; --p) {
            const int a = ids[p-1], b = ids[p];
            const bool image = a == 13 || (b == 10 && a != 10 && a != 12);
            const bool message = a == 2 || a == 4 || a == 8 || b == 3 || b == 7;
            const bool call = b == 9;
            const bool meta = a == 6 || a == 18 || a == 37;
            // Keep a one-row fallback for an identical retry: logits need a forward().
            const bool retry = pre_tail < 0 && p == n-1 && (b == 4 || b == 8);
            if (image || message || call || meta || retry || p == pre_tail)
                cuts.push_back(p);
        }
        std::reverse(cuts.begin(), cuts.end());
    }
    int clamp(int start, int span) const {
        auto it = std::upper_bound(cuts.begin(), cuts.end(), start);
        return it == cuts.end() ? span : std::min(span, *it - start);
    }
    bool has(int pos) const {
        return std::binary_search(cuts.begin(), cuts.end(), pos);
    }
};
}

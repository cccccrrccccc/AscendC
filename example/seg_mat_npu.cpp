/**
 * 段树 + NPU BatchedSmallMatMul 集成
 *
 * 编译:
 *   mkdir -p build && cd build && cmake .. && make -j4
 *   LD_LIBRARY_PATH=$LD_LIBRARY_PATH:../../BatchedSmallMatMul/build ./seg_mat_npu
 */

#include <cstdint>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include "npu_matmul_api.h"

using namespace std;
typedef long long int ll;

const int MAXN = 1e5 + 5;
const ll MOD = 1e9 + 7;
const int MAT_DIM = 4;  // 改成 32/64/100 测试 NPU 加速

template <int D>
struct mat {
    ll a[D][D];
    mat() { memset(a, 0, sizeof(a)); }
    void print() {
        for (int i = 0; i < D; i++) {
            for (int j = 0; j < D; j++) cout << a[i][j] << " ";
            cout << endl;
        }
    }
};

#define ls  (p * 2)
#define rs  (p * 2 + 1)
#define mid ((l + r) / 2)

template <int D>
struct sgt {
    mat<D> tr[MAXN << 2];
    void* npu_ctx;

    sgt() : npu_ctx(nullptr) {}

    // ─── CPU 单次矩阵乘 ─────────────────────────────────
    mat<D> cpu_mul(const mat<D> &A, const mat<D> &B) {
        mat<D> c;
        for (int i = 0; i < D; i++)
            for (int k = 0; k < D; k++)
                for (int j = 0; j < D; j++)
                    c.a[i][j] = (c.a[i][j] + 1LL * A.a[i][k] * B.a[k][j]) % MOD;
        return c;
    }

    void pushup(int p) { tr[p] = cpu_mul(tr[ls], tr[rs]); }

    // ─── NPU 批量 pushup ─────────────────────────────────
    void batch_pushup(const vector<int> &parent_idx,
                      const vector<int> &left_idx,
                      const vector<int> &right_idx) {
        int cnt = parent_idx.size();
        if (cnt == 0) return;

        float* hA = new float[cnt * D * D]();
        float* hB = new float[cnt * D * D]();
        float* hC = new float[cnt * D * D]();

        for (int k = 0; k < cnt; k++) {
            auto &A = tr[left_idx[k]], &B = tr[right_idx[k]];
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++) {
                    hA[k * D * D + i * D + j] = (float)A.a[i][j];
                    hB[k * D * D + i * D + j] = (float)B.a[i][j];
                }
        }

        npu_matmul_batch(npu_ctx, D, cnt, hA, hB, hC, 0);

        for (int k = 0; k < cnt; k++) {
            auto &C = tr[parent_idx[k]];
            for (int i = 0; i < D; i++)
                for (int j = 0; j < D; j++) {
                    float v = hC[k * D * D + i * D + j];
                    C.a[i][j] = (ll)(fmod(fabs(v), (float)MOD) + 0.5f) % MOD;
                }
        }

        delete[] hA; delete[] hB; delete[] hC;
    }

    // ─── 一次 DFS：铺叶子 + 收集内部节点 (p, 深度) ──────
    // 返回当前子树的深度（0=叶子）
    int dfs_set_leaves(int p, int l, int r, const mat<D> &base,
                       vector<pair<int,int>> &internal) {
        if (l == r) { tr[p] = base; return 0; }
        int ld = dfs_set_leaves(ls, l, mid, base, internal);
        int rd = dfs_set_leaves(rs, mid + 1, r, base, internal);
        int d = max(ld, rd) + 1;
        internal.push_back({p, d});
        return d;
    }

    // ─── build_npu：自底向上分层 NPU 批量计算 ────────────
    void build_npu(const mat<D> &base) {
        // 1. 一次 DFS：设置所有叶子 + 收集所有内部节点的深度
        vector<pair<int,int>> internal;
        dfs_set_leaves(1, 1, MAXN, base, internal);

        // 2. 按深度分组
        int maxDepth = 0;
        for (auto &pr : internal) maxDepth = max(maxDepth, pr.second);
        vector<vector<int>> levels(maxDepth + 1);
        for (auto &pr : internal) levels[pr.second].push_back(pr.first);

        // 3. 从浅到深（= 从叶子往根）逐层 NPU 批量 pushup
        for (int d = 1; d <= maxDepth; d++) {
            vector<int> parents, lefts, rights;
            for (int p : levels[d]) {
                parents.push_back(p);
                lefts.push_back(ls);
                rights.push_back(rs);
            }
            batch_pushup(parents, lefts, rights);
        }
    }

    // ─── update / query：单次操作走 CPU ──────────────────
    void update(int p, int l, int r, int x, const mat<D> &v) {
        if (l == r) { tr[p] = v; }
        else {
            if (x <= mid) update(ls, l, mid, x, v);
            else update(rs, mid + 1, r, x, v);
            pushup(p);
        }
    }

    mat<D> query(int p, int l, int r, int L, int R) {
        if (L <= l && r <= R) return tr[p];
        if (R <= mid) return query(ls, l, mid, L, R);
        if (L > mid) return query(rs, mid + 1, r, L, R);
        return cpu_mul(query(ls, l, mid, L, R), query(rs, mid + 1, r, L, R));
    }
};

sgt<MAT_DIM> tree;

int main() {
    tree.npu_ctx = npu_matmul_init(0);
    if (!tree.npu_ctx) { cerr << "NPU 初始化失败" << endl; return 1; }

    mat<MAT_DIM> base;
    for (int i = 0; i < MAT_DIM; i++)
        for (int j = 0; j < MAT_DIM; j++)
            base.a[i][j] = (i + j) % 2;

    tree.build_npu(base);              // ← 这里实际调用了 batch_pushup

    mat<MAT_DIM> tmp;
    for (int i = 0; i < MAT_DIM; i++)
        for (int j = 0; j < MAT_DIM; j++)
            tmp.a[i][j] = (i + j) % 2;
    tree.update(1, 1, MAXN, 5, tmp);

    tree.query(1, 1, MAXN, 1, 1).print();
    cout << "---" << endl;
    tree.query(1, 1, MAXN, 5, 5).print();

    npu_matmul_destroy(tree.npu_ctx);
    return 0;
}

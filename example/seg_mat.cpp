#include<bits/stdc++.h>
using namespace std;
typedef long long int ll;
const int MAXN=1e5+5;
const ll mod=1e9+7;
const int MAT_DIM=4;  // 自定义矩阵维度，修改此处即可

template<int D>
struct mat{
    ll a[D][D];

    mat(){
        memset(a,0,sizeof(a));
    }

    mat operator*(const mat &b)const{
        mat c;
        for(int i=0;i<D;i++){
            for(int j=0;j<D;j++){
                for(int k=0;k<D;k++){
                    c.a[i][j]=(c.a[i][j]+1LL*a[i][k]*b.a[k][j])%mod;
                }
            }
        }
        return c;
    }

    void print(){
        for(int i=0;i<D;i++){
            for(int j=0;j<D;j++){
                cout<<a[i][j]<<" ";
            }
            cout<<endl;
        }
    }
};

#define ls p*2
#define rs p*2+1
#define mid (l+r)/2

template<int D>
struct sgt{
    mat<D> tr[MAXN<<2];

    void pushup(int p){
        tr[p]=tr[ls]*tr[rs];
    }

    void build(int p,int l,int r,const mat<D> &base){
        if(l==r){
            tr[p]=base;
        }
        else{
            build(ls,l,mid,base);
            build(rs,mid+1,r,base);
            pushup(p);
        }
    }

    void update(int p,int l,int r,int x,const mat<D> &v){
        if(l==r){
            tr[p]=v;
        }
        else{
            if(x<=mid) update(ls,l,mid,x,v);
            else update(rs,mid+1,r,x,v);
            pushup(p);
        }
    }

    mat<D> query(int p,int l,int r,int L,int R){
        if(L<=l&&r<=R) return tr[p];
        else{
            if(R<=mid) return query(ls,l,mid,L,R);
            else if(L>mid) return query(rs,mid+1,r,L,R);
            else return query(ls,l,mid,L,R)*query(rs,mid+1,r,L,R);
        }
    }
};

typedef mat<MAT_DIM> Mat;
sgt<MAT_DIM> tree;

mat<MAT_DIM> base_matrix(){
    mat<MAT_DIM> m;
    for(int i=0;i<MAT_DIM;i++)
        for(int j=0;j<MAT_DIM;j++)
            m.a[i][j]=(i+j)%2;
    return m;
}

int main(){
    tree.build(1,1,MAXN,base_matrix());

    mat<MAT_DIM> tmp;
    for(int i=0;i<MAT_DIM;i++)
        for(int j=0;j<MAT_DIM;j++)
            tmp.a[i][j]=(i+j)%2;
    tree.update(1,1,MAXN,5,tmp);

    mat<MAT_DIM> ans1=tree.query(1,1,MAXN,1,1);
    mat<MAT_DIM> ans2=tree.query(1,1,MAXN,5,5);
    ans1.print();
    ans2.print();
    return 0;
}

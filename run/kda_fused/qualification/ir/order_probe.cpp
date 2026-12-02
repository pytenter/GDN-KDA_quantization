#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>
#include <algorithm>
#include <string>
using namespace std;
static float x[2048],truth[2][2048],op[128][128];
static void input(const char* fn,float*v){ FILE*f=fopen(fn,"rb"); if(!f||fread(v,4,2048,f)!=2048)exit(2);fclose(f);}
float combine(float *s,int n,int type){
 if(type<2){float out=0;for(int i=0;i<n;i++)out+=s[type?n-1-i:i];return out;}
 if(type==2){for(int size=n/2;size;size/=2)for(int i=0;i<size;i++)s[i]+=s[i+size];return s[0];}
 for(int size=1;size<n;size*=2)for(int i=0;i<n;i+=2*size)s[i]+=s[i+size];return s[0];
}
int main(){input("x.f32",x);input("y0.f32",truth[0]);input("y1.f32",truth[1]);for(int k=0;k<128;k++)for(int j=0;j<128;j++)op[k][j]=__builtin_parity(k&j)?-0.08838834764831845f:0.08838834764831845f;
vector<pair<int,string>>sc[2];
for(int L=1;L<=128;L*=2)for(int C=1;C<=128/L;C*=2)for(int fused=0;fused<2;fused++)for(int rev=0;rev<2;rev++)for(int red=0;red<4;red++){
 int ok[2]={};
 for(int n=0;n<2048;n++){float a[128]={};int h=n/128,j=n%128;
 for(int i=0;i<128;i++){int k=rev?127-i:i;int lane=(k/C)%L;float v=x[h*128+k],b=op[k][j];a[lane]=fused?fmaf(v,b,a[lane]):a[lane]+v*b;}
 float out=combine(a,L,red);
 for(int t=0;t<2;t++)ok[t]+=(truth[t][n]==out);
 }
 char buf[160];sprintf(buf,"lanes=%d chunk=%d fma=%d rev=%d reduce=%d",L,C,fused,rev,red);
 for(int t=0;t<2;t++)sc[t].push_back({ok[t],buf});
}
for(int t=0;t<2;t++){sort(sc[t].rbegin(),sc[t].rend());for(int i=0;i<8;i++)printf("%d %d %s\n",t,sc[t][i].first,sc[t][i].second.c_str());}}

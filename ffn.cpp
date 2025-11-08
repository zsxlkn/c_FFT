// ffn.cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cassert>
#include <bitset>
#include <chrono>
using namespace std;

struct Complex {
    double r, i;
    Complex() : r(0), i(0) {}
    Complex(double r, double i) : r(r), i(i) {}

    inline void real(const double& x) { this->r = x; }
    inline double real() const { return r; }

    inline Complex operator + (const Complex& rhs) const {
        return Complex(r + rhs.r, i + rhs.i);
    }
    inline Complex operator - (const Complex& rhs) const {
        return Complex(r - rhs.r, i - rhs.i);
    }
    inline Complex operator * (const Complex& rhs) const {
        return Complex(r * rhs.r - i * rhs.i, r * rhs.i + i * rhs.r);
    }
    inline void operator /= (const double& x) {
        r /= x; i /= x;
    }
    inline void operator *= (const Complex& rhs) {
        *this = Complex(r * rhs.r - i * rhs.i, r * rhs.i + i * rhs.r);
    }
    inline void operator += (const Complex& rhs) {
        r += rhs.r; i += rhs.i;
    }
    inline Complex conj() const {
        return Complex(r, -i);
    }

    friend ostream& operator<<(ostream& os, const Complex& c);
};

ostream& operator<<(ostream& os, const Complex& c) {
    os << "(" << c.r << (c.i >= 0 ? "+" : "") << c.i << "i)";
    return os;
}
//cout << c; 其实就是在调用：operator<<(cout, c);



bool inverse = false;
const long int N = 2<<20; // 适当放大
constexpr double PI = 3.14159265358979323846;

inline Complex omega(const int& n, const int& k) {
    // 前向 e^{+i 2πk/n}；若你更习惯前向用负号，可把 sin 取反或取共轭，保持正反一致即可
    Complex w(cos(2 * PI / n * k), sin(2 * PI / n * k));
    return inverse ? w.conj() : w;
}

inline bool is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

inline void fft(Complex* a, const int& n) {
    assert(is_power_of_two(n));          // 保证是 2 的幂
    if (n == 1) return;

    static Complex buf[N];
    assert(n <= N);                       // 保证缓冲区足够大

    const int m = n >> 1;

    // 偶数位放前半，奇数位放后半
    for (int i = 0; i < m; ++i) {
        buf[i] = a[i << 1];
        buf[i + m] = a[(i << 1) | 1];
    }

    // 注意：拷贝 n 个元素，不是 n+1
    memcpy(a, buf, sizeof(Complex) * n);

    Complex* a1 = a;
    Complex* a2 = a + m;

    fft(a1, m);
    fft(a2, m);

    for (int i = 0; i < m; ++i) {
        Complex t = omega(n, i);
        buf[i] = a1[i] + t * a2[i];
        buf[i + m] = a1[i] - t * a2[i];
    }

    memcpy(a, buf, sizeof(Complex) * n); // 同样是 n
}


struct FastFourierTransform {
    static constexpr int N = 2 << 20;               // 例如最大支持 2^20
    Complex omega[N], omegaInverse[N];

    static inline bool is_pow2(int x) { return x > 0 && (x & (x - 1)) == 0; }

    void init(const int n) {
        assert(is_pow2(n) && n <= N);
        for (int i = 0; i < n; ++i) {
            omega[i] = Complex(std::cos(2 * PI * i / n), std::sin(2 * PI * i / n));
            omegaInverse[i] = omega[i].conj();
        }
    }

    void transform(Complex* a, const int n, const Complex* tw) {
        assert(is_pow2(n) && n <= N);

        // bit-reversal
        for (int i = 0, j = 0; i < n; ++i) {
            if (i < j) std::swap(a[i], a[j]);
            for (int l = n >> 1; (j ^= l) < l; l >>= 1);
        }

        // iterative butterflies
        for (int len = 2; len <= n; len <<= 1) //每次长度都增加2倍数
        {
            int m = len >> 1; //m是当前长度的一半，有m个频率
            for (Complex* p = a; p != a + n; p += len) //p += len表示很多组 // 每个 block 的起点
            {
                for (int i = 0; i < m; ++i)   // 每个蝶形的内部索引
                {
                    // twiddle = exp(±i 2π i / len) = tw[(n/len)*i]
                    Complex t = tw[(n / len) * i] * p[m + i]; // 旋转因子乘下半部分
                    Complex u = p[i];                         // 上半部分
                    p[i] = u + t;                               // 输出上支
                    p[i + m] = u - t;                            // 输出下支
                }
            }
        }
    }

    void dft(Complex* a, const int n) {
        transform(a, n, this->omega);
    }

    void idft(Complex* a, const int n) {
        transform(a, n, omegaInverse);
        for (int i = 0; i < n; ++i) a[i] /= n;
    }
} FFT; //定义并实例化了一个全局对象




int main() {
    {
        const int n = 2 <<20; // 2 的幂
        vector<Complex> a(n);

        // 准备数据：a[k] = k
        for (int i = 0; i < n; ++i) {
            a[i] = Complex(i, 0);
        }

        // 开始计时
        auto start = std::chrono::high_resolution_clock::now();
        // 前向 FFT
        inverse = false;
        fft(a.data(), n);

        cout << "FFT: ";
        //for (int i = 0; i < n; ++i) cout << a[i] << (i + 1 == n ? "\n" : " ");

        // 结束计时
        auto end = std::chrono::high_resolution_clock::now();

        // 计算时间差
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "代码运行时间: " << duration.count() << " 微秒" << std::endl;
        std::cout << "代码运行时间: " << duration.count() / 1000.0 << " 毫秒" << std::endl;
        std::cout << "代码运行时间: " << duration.count() / 1000000.0 << " 秒" << std::endl;


        // 逆变换（还原）
        //inverse = true;
        //fft(a.data(), n);
        // 归一化
       // for (int i = 0; i < n; ++i) a[i] /= n;

        //cout << "IFFT: ";
        //for (int i = 0; i < n; ++i) cout << a[i] << (i + 1 == n ? "\n" : " ");
    }

    {
        // 1) 选择长度 n（必须是 2 的幂，且 n <= N）
        const int n = 2 << 20;

        // 2) 准备输入数据：a[k] = k（实数信号）
        vector<Complex> a(n);
        for (int i = 0; i < n; ++i) a[i] = Complex(i, 0);

        // 开始计时
        auto start = std::chrono::high_resolution_clock::now();
        // 3) 初始化旋转因子（必须在 dft/idft 前、且与 n 一致）
        FFT.init(n);

        // 4) 前向 FFT（就地变换）
        FFT.dft(a.data(), n);

        cout << "FFT result:\n";
        //for (int i = 0; i < n; ++i) cout << a[i] << (i + 1 == n ? '\n' : ' ');

        // 结束计时
        auto end = std::chrono::high_resolution_clock::now();

        // 计算时间差
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "代码运行时间: " << duration.count() << " 微秒" << std::endl;
        std::cout << "代码运行时间: " << duration.count() / 1000.0 << " 毫秒" << std::endl;
        std::cout << "代码运行时间: " << duration.count() / 1000000.0 << " 秒" << std::endl;




        // 5) 逆变换（还原时内部已整体 /n）
        //FFT.idft(a.data(), n);

        //cout << "\nAfter IFFT (should recover original):\n";
        //for (int i = 0; i < n; ++i) cout << a[i] << (i + 1 == n ? '\n' : ' ');
    }

    {
        constexpr int n = 8;
        int a[n]{ 0,1,2,3,4,5,6,7 };
        for (int i = 0, j = 0; i < n; ++i) {
            if (i < j) std::swap(a[i], a[j]);
            for (int l = n >> 1; (j ^= l) < l; l >>= 1);
        }
    }

    return 0;
}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "ops.h"

static int failures = 0;

static void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

// confronto tra float con tolleranza
static bool close(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}

// copia n valori in un tensore
static void fill(Tensor& t, const float* values, size_t n) {
    for (size_t i = 0; i < n; ++i) t.data[i] = values[i];
}

// controlla che i primi n elementi del tensore coincidano con quelli attesi
static bool matches(const Tensor& t, const float* expected, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!close(t.data[i], expected[i])) return false;
    }
    return true;
}

static void test_relu() {
    Tensor in({2, 3});
    Tensor out({2, 3});

    const float input[6]    = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    const float expected[6] = { 0.0f,  0.0f, 0.0f, 1.0f, 2.0f, 3.0f};

    for (int i = 0; i < 6; ++i) in.data[i] = input[i];

    relu(in, out);

    bool ok = true;
    for (int i = 0; i < 6; ++i) {
        if (out.data[i] != expected[i]) ok = false;
    }
    check(ok, "relu");
}

static void test_add() {
    Tensor a({2, 3});
    Tensor b({2, 3});
    Tensor out({2, 3});

    const float va[6]       = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float vb[6]       = {0.5f, -2.0f, 10.0f, 0.0f, -5.0f, 0.25f};
    const float expected[6] = {1.5f, 0.0f, 13.0f, 4.0f, 0.0f, 6.25f};

    for (int i = 0; i < 6; ++i) {
        a.data[i] = va[i];
        b.data[i] = vb[i];
    }

    add(a, b, out);

    bool ok = true;
    for (int i = 0; i < 6; ++i) {
        if (out.data[i] != expected[i]) ok = false;
    }
    check(ok, "add");
}

static void test_softmax() {
    Tensor in({2, 3});
    Tensor out({2, 3});

    // riga 0: valori normali; riga 1: valori enormi (test di stabilità)
    const float input[6] = {1.0f, 2.0f, 3.0f, 1000.0f, 1001.0f, 1002.0f};
    for (int i = 0; i < 6; ++i) in.data[i] = input[i];

    softmax(in, out);

    const float expected[3] = {0.09003057f, 0.24472847f, 0.66524096f};

    // le due righe devono dare lo stesso risultato atteso
    bool ok_values = true;
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!close(out.data[r * 3 + c], expected[c])) ok_values = false;
        }
    }
    check(ok_values, "softmax values (incl. large inputs)");

    // ogni riga deve sommare a 1
    bool ok_sum = true;
    for (int r = 0; r < 2; ++r) {
        float sum = 0.0f;
        for (int c = 0; c < 3; ++c) sum += out.data[r * 3 + c];
        if (!close(sum, 1.0f)) ok_sum = false;
    }
    check(ok_sum, "softmax rows sum to 1");
}

static void test_maxpool() {
    // Test 1: immagine 4x4, finestra 2x2, passo 2 -> 2x2
    {
        Tensor in({1, 1, 4, 4});
        Tensor out({1, 1, 2, 2});
        for (int i = 0; i < 16; ++i) in.data[i] = static_cast<float>(i + 1);

        maxpool2d(in, out, 2, 2);

        const float expected[4] = {6.0f, 8.0f, 14.0f, 16.0f};
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            if (out.data[i] != expected[i]) ok = false;
        }
        check(ok, "maxpool 4x4 k=2 s=2");
    }

    // Test 2: 2 canali 2x2 con soli valori negativi, finestra 2x2 -> 1x1 per canale
    {
        Tensor in({1, 2, 2, 2});
        Tensor out({1, 2, 1, 1});
        const float input[8] = {-4.0f, -3.0f, -2.0f, -1.0f,   // canale 0
                                -5.0f, -9.0f, -7.0f, -8.0f};  // canale 1
        for (int i = 0; i < 8; ++i) in.data[i] = input[i];

        maxpool2d(in, out, 2, 2);

        const bool ok = (out.data[0] == -1.0f) && (out.data[1] == -5.0f);
        check(ok, "maxpool negative values, 2 channels");
    }
}

static void test_conv2d() {
    // Test 1: immagine 3x3, filtro 2x2, passo 1, bias 1 -> 2x2
    {
        Tensor in({1, 1, 3, 3});
        Tensor w({1, 1, 2, 2});
        Tensor bias({1});
        Tensor out({1, 1, 2, 2});

        const float vin[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        const float vw[4]  = {1, 2, 3, 4};
        const float vb[1]  = {1};
        fill(in, vin, 9);
        fill(w, vw, 4);
        fill(bias, vb, 1);

        conv2d(in, w, bias, out, 1);

        const float expected[4] = {38, 48, 68, 78};
        check(matches(out, expected, 4), "conv2d 3x3 * 2x2, bias");
    }

    // Test 2: 2 canali in ingresso, 2 filtri, finestra = tutta l'immagine -> 1x1
    {
        Tensor in({1, 2, 2, 2});
        Tensor w({2, 2, 2, 2});
        Tensor bias({2});
        Tensor out({1, 2, 1, 1});

        const float vin[8] = {1, 2, 3, 4,    // canale 0
                              5, 6, 7, 8};   // canale 1
        const float vw[16] = {1, 1, 1, 1,    // filtro 0, canale 0
                              0, 0, 0, 0,    // filtro 0, canale 1
                              0, 0, 0, 0,    // filtro 1, canale 0
                              1, 0, 0, 2};   // filtro 1, canale 1
        const float vb[2]  = {0.0f, 0.5f};
        fill(in, vin, 8);
        fill(w, vw, 16);
        fill(bias, vb, 2);

        conv2d(in, w, bias, out, 1);

        const float expected[2] = {10.0f, 21.5f};
        check(matches(out, expected, 2), "conv2d multi-channel, multi-filter");
    }

    // Test 3: immagine 4x4, filtro 2x2 di uni, passo 2 -> 2x2 (somma dei blocchi)
    {
        Tensor in({1, 1, 4, 4});
        Tensor w({1, 1, 2, 2});
        Tensor bias({1});
        Tensor out({1, 1, 2, 2});

        for (int i = 0; i < 16; ++i) in.data[i] = static_cast<float>(i + 1);
        const float vw[4] = {1, 1, 1, 1};
        const float vb[1] = {0};
        fill(w, vw, 4);
        fill(bias, vb, 1);

        conv2d(in, w, bias, out, 2);

        const float expected[4] = {14, 22, 46, 54};
        check(matches(out, expected, 4), "conv2d stride 2");
    }
}

static void test_batchnorm() {
    // [N=1, C=2, H=1, W=2], eps = 0 per avere numeri tondi
    Tensor in({1, 2, 1, 2});
    Tensor gamma({2});
    Tensor beta({2});
    Tensor mean({2});
    Tensor var({2});
    Tensor out({1, 2, 1, 2});

    const float vin[4]    = {1, 3,    // canale 0
                             2, 6};   // canale 1
    const float vgamma[2] = {2.0f, 1.0f};
    const float vbeta[2]  = {1.0f, 0.5f};
    const float vmean[2]  = {2.0f, 0.0f};
    const float vvar[2]   = {1.0f, 4.0f};
    fill(in, vin, 4);
    fill(gamma, vgamma, 2);
    fill(beta, vbeta, 2);
    fill(mean, vmean, 2);
    fill(var, vvar, 2);

    batchnorm(in, gamma, beta, mean, var, out, 0.0f);

    const float expected[4] = {-1.0f, 3.0f, 1.5f, 3.5f};
    check(matches(out, expected, 4), "batchnorm 2 channels, eps=0");
}

int main() {
    test_relu();
    test_add();
    test_softmax();
    test_maxpool();
    test_conv2d();
    test_batchnorm();
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

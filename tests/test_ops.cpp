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

int main() {
    test_relu();
    test_add();
    test_softmax();
    test_maxpool();
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

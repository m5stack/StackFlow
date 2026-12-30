/*
 * SPDX-FileCopyrightText: 2024 M5Stack Technology CO LTD
 *
 * SPDX-License-Identifier: MIT
 */
#include "StackFlowUtil.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace StackFlows;

namespace {

int g_checks   = 0;
int g_failures = 0;

std::string bytes_hex(const std::string &s)
{
    static const char *hex = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 0x0F]);
    }
    return out;
}

std::string display(const std::string &s)
{
    std::string out;
    for (unsigned char c : s) {
        if (c >= 32 && c < 127 && c != '\\') {
            out.push_back((char)c);
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02X", c);
            out += buf;
        }
    }
    return out;
}

std::string from_hex(const char *hex)
{
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    std::string out;
    for (size_t i = 0; hex[i] && hex[i + 1]; i += 2) {
        out.push_back((char)((nibble(hex[i]) << 4) | nibble(hex[i + 1])));
    }
    return out;
}

void expect_str(const char *name, const std::string &got, const std::string &want)
{
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::printf("FAIL %s\n  got : [%s] hex=%s\n  want: [%s] hex=%s\n", name, display(got).c_str(),
                    bytes_hex(got).c_str(), display(want).c_str(), bytes_hex(want).c_str());
    }
}

void expect_hex(const char *name, const std::string &got, const char *want_hex)
{
    expect_str(name, got, from_hex(want_hex));
}

void expect_int(const char *name, int got, int want)
{
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::printf("FAIL %s\n  got : %d\n  want: %d\n", name, got, want);
    }
}

void expect_get(const char *name, const std::string &json, const std::string &key, const std::string &want)
{
    expect_str(name, sample_json_str_get(json, key), want);
}

std::string stream_msg(const std::string &delta_json, bool finish)
{
    std::string msg = "{\"created\":1765000000,\"data\":{\"delta\":\"" + delta_json + "\",\"finish\":";
    msg += finish ? "true" : "false";
    msg += ",\"index\":3},\"error\":{\"code\":0,\"message\":\"\"},\"object\":\"llm.utf-8.stream\","
           "\"request_id\":\"llm_inference\",\"work_id\":\"llm.1001\"}";
    return msg;
}

void test_issue_regressions()
{
    std::string msg  = stream_msg("}", false);
    std::string data = sample_json_str_get(msg, "data");
    expect_str("issue-1 data", data, "{\"delta\":\"}\",\"finish\":false,\"index\":3}");
    expect_str("issue-1 delta", sample_json_str_get(data, "delta"), "}");
    expect_str("issue-1 finish", sample_json_str_get(data, "finish"), "false");

    msg  = stream_msg("end}", true);
    data = sample_json_str_get(msg, "data");
    expect_str("issue-2 data", data, "{\"delta\":\"end}\",\"finish\":true,\"index\":3}");
    expect_str("issue-2 finish", sample_json_str_get(data, "finish"), "true");

    msg  = stream_msg("C:\\\\", false);
    data = sample_json_str_get(msg, "data");
    expect_str("issue-3 data", data, "{\"delta\":\"C:\\\\\",\"finish\":false,\"index\":3}");
    expect_str("issue-3 delta", sample_json_str_get(data, "delta"), "C:\\\\");

    msg  = stream_msg(" {", true);
    data = sample_json_str_get(msg, "data");
    expect_str("issue-1 open data", data, "{\"delta\":\" {\",\"finish\":true,\"index\":3}");
    expect_str("issue-1 open delta", sample_json_str_get(data, "delta"), " {");
    expect_str("issue-1 open finish", sample_json_str_get(data, "finish"), "true");

    expect_hex("issue-4 surrogate", sample_unescapeString("\\uD83D\\uDE00"), "F09F9880");
    expect_hex("issue-4 BMP", sample_unescapeString("\\u3042"), "E38182");

    std::string out = "junk";
    expect_int("issue-5 empty ret", encode_base64("", out), 0);
    expect_str("issue-5 empty out", out, "");
    out.clear();
    expect_int("issue-5 abc ret", encode_base64("abc", out), 4);
    expect_str("issue-5 abc out", out, "YWJj");

    msg = stream_msg("hello", false);
    expect_str("msg object", sample_json_str_get(msg, "object"), "llm.utf-8.stream");
    expect_str("msg request_id", sample_json_str_get(msg, "request_id"), "llm_inference");
    expect_str("msg work_id", sample_json_str_get(msg, "work_id"), "llm.1001");
    expect_str("msg data", sample_json_str_get(msg, "data"), "{\"delta\":\"hello\",\"finish\":false,\"index\":3}");
}

void test_parser()
{
    expect_get("p string", "{\"a\":\"hello\"}", "a", "hello");
    expect_get("p escapes raw", "{\"a\":\"x\\\"y\\\\z\\n\\u0041\"}", "a", "x\\\"y\\\\z\\n\\u0041");
    expect_get("p key in value ignored", "{\"a\":\"\\\"b\\\":1\",\"b\":2}", "b", "2");
    expect_get("p key in value raw", "{\"a\":\"\\\"b\\\":1\",\"b\":2}", "a", "\\\"b\\\":1");
    expect_get("p brace in value", "{\"a\":\"x}y{z\",\"b\":[1,{\"c\":\"}\"}]}", "b", "[1,{\"c\":\"}\"}]");
    expect_get("p object value", "{\"a\":{\"x\":\"}\",\"y\":[1,2]},\"z\":1}", "a", "{\"x\":\"}\",\"y\":[1,2]}");
    expect_get("p object array", "{\"data\":[{\"a\":1},{\"b\":2}],\"object\":\"x\"}", "data",
               "[{\"a\":1},{\"b\":2}]");
    expect_get("p string array", "{\"data\":[\"a\",\"b]\"],\"object\":\"x\"}", "data", "[\"a\",\"b]\"]");
    expect_get("p scalar true", "{\"a\":true}", "a", "true");
    expect_get("p scalar num", "{\"a\":  -12.5e2 }", "a", "-12.5e2");
    expect_get("p scalar null", "{\"a\":null}", "a", "null");
    expect_get("p whitespace", "  {  \"a\"  :  \"b\"  , \"c\":1 } ", "a", "b");
    expect_get("p pretty whitespace", "{\n\t\"a\" :\t\"b\"\n}", "a", "b");
    expect_get("p empty string", "{\"a\":\"\"}", "a", "");
    expect_get("p missing", "{\"a\":1}", "b", "");
    expect_get("p nested missing", "{\"a\":{\"b\":1}}", "c", "");
    expect_get("p nested fallback", "{\"a\":{\"data\":\"x\"}}", "data", "x");
    expect_get("p payload", "{\"payload\":{\"data\":\"nested\"},\"data\":\"top\"}", "payload",
               "{\"data\":\"nested\"}");
    expect_get("p finish in delta", "{\"delta\":\"\\\"finish\\\":true\",\"finish\":false}", "finish", "false");
    // 值恰好等于 key 时，find 会先命中字符串值，应跳过并找到后面真正的 key
    expect_get("p value equals key", "{\"payload\":\"data\",\"data\":\"top\"}", "data", "top");
    expect_get("p delta equals finish", "{\"delta\":\"finish\",\"finish\":true,\"index\":0}", "finish", "true");
    expect_get("p duplicate first", "{\"a\":1,\"a\":2}", "a", "1");
    expect_get("p utf8", "{\"a\":\"你好😀\"}", "a", "你好😀");
    expect_get("p key with space", "{\"a b\":\"v\"}", "a b", "v");
    expect_get("p empty object", "{\"a\":{}}", "a", "{}");
    expect_get("p empty array", "{\"a\":[]}", "a", "[]");
    expect_get("p array root", "[{\"a\":1},{\"b\":2}]", "b", "2");

    expect_get("p malformed object value", "{\"a\":{\"b\":1", "a", "");
    expect_get("p truncated string", "{\"a\":\"xyz", "a", "");
    expect_get("p truncated key", "{\"a", "a", "");
    expect_get("p garbage", "not json", "a", "");
    expect_get("p empty input", "", "a", "");
    expect_get("p truncated root balanced value", "{\"a\":{\"b\":1}", "a", "{\"b\":1}");
}

void test_unescape()
{
    expect_str("u newline", sample_unescapeString("a\\nb"), "a\nb");
    expect_str("u tab", sample_unescapeString("a\\tb"), "a\tb");
    expect_str("u cr", sample_unescapeString("a\\rb"), "a\rb");
    expect_str("u bs", sample_unescapeString("a\\bb"), "a\bb");
    expect_str("u ff", sample_unescapeString("\\f"), "\f");
    expect_str("u slash", sample_unescapeString("\\/"), "/");
    expect_str("u quote", sample_unescapeString("\\\""), "\"");
    expect_str("u backslash", sample_unescapeString("\\\\"), "\\");

    expect_hex("u 0041", sample_unescapeString("\\u0041"), "41");
    expect_hex("u 3042", sample_unescapeString("\\u3042"), "E38182");
    expect_hex("u 00e9 lower", sample_unescapeString("\\u00e9"), "C3A9");
    expect_hex("u pair", sample_unescapeString("\\uD83D\\uDE00"), "F09F9880");
    expect_hex("u pair 20bb7", sample_unescapeString("\\uD842\\uDFB7"), "F0A0AEB7");
    expect_hex("u two pairs", sample_unescapeString("\\uD83D\\uDE00\\uD83D\\uDE00"), "F09F9880F09F9880");
    expect_hex("u pair middle", sample_unescapeString("x\\uD83D\\uDE00y"), "78F09F988079");
    expect_hex("u lone high", sample_unescapeString("\\uD83D"), "5C7544383344");
    expect_hex("u lone low", sample_unescapeString("\\uDE00"), "5C7544453030");
    expect_hex("u high + A", sample_unescapeString("\\uD83D\\u0041"), "5C754438334441");
    expect_hex("u high high low", sample_unescapeString("\\uD83D\\uD83D\\uDE00"), "5C7544383344F09F9880");
    expect_hex("u high bad chars", sample_unescapeString("\\uD83Dxx"), "5C75443833447878");
    expect_hex("u high truncated low", sample_unescapeString("\\uD83D\\uDE0"), "5C75443833445C75444530");
    expect_hex("u bad hex", sample_unescapeString("\\uD83D\\uZZZZ"), "5C75443833445C755A5A5A5A");
    expect_hex("u at end", sample_unescapeString("\\u"), "5C75");
    expect_str("u trailing backslash", sample_unescapeString("abc\\"), "abc\\");
    expect_str("u trailing double backslash", sample_unescapeString("abc\\\\"), "abc\\");
    expect_hex("u escaped backslash u", sample_unescapeString("\\\\uD83D"), "5C7544383344");
    expect_hex("u raw utf8", sample_unescapeString("你好😀"), "E4BDA0E5A5BDF09F9880");
    expect_hex("u nul", sample_unescapeString("a\\u0000b"), "610062");
    expect_str("u ucs2", sample_unescapeString("\\uD83D\\uDE00", true), "\\uD83D\\uDE00");
}

void test_base64()
{
    struct Case {
        const char *name;
        std::string in;
        std::string want;
        int want_ret;
    };
    const Case cases[] = {
        {"b64 empty", "", "", 0},
        {"b64 a", "a", "YQ==", 4},
        {"b64 ab", "ab", "YWI=", 4},
        {"b64 abc", "abc", "YWJj", 4},
        {"b64 abcd", "abcd", "YWJjZA==", 8},
        {"b64 binary", std::string("\x00\x01\x02", 3), "AAEC", 4},
    };
    for (const auto &c : cases) {
        std::string out = "junk";
        expect_int(c.name, encode_base64(c.in, out), c.want_ret);
        expect_str(c.name, out, c.want);
    }

    std::string big(1000, 'x');
    std::string enc;
    expect_int("b64 big ret", encode_base64(big, enc), 1336);
    expect_int("b64 big size", (int)enc.size(), 1336);
    std::string dec;
    decode_base64(enc, dec);
    expect_str("b64 roundtrip", dec, big);
    std::string out = "junk";
    expect_int("b64 decode empty", decode_base64("", out), 0);
    expect_str("b64 decode empty out", out, "");
}

void test_stream_integration()
{
    const std::string samples[] = {
        "",
        "}",
        "{",
        "{{}}",
        "C:\\",
        "line1\nline2",
        "quote \" and slash \\ end",
        "emoji 😀 and 𠮷",
        "{\"a\":1}",
    };
    for (size_t i = 0; i < sizeof(samples) / sizeof(samples[0]); ++i) {
        const std::string raw = sample_escapeString(samples[i]);
        const std::string msg = stream_msg(raw, false);
        const std::string data = sample_json_str_get(msg, "data");
        const std::string delta = sample_json_str_get(data, "delta");
        std::string label = "stream[delta " + std::to_string(i) + "]";
        expect_str((label + " raw").c_str(), delta, raw);
        expect_str((label + " decoded").c_str(), sample_unescapeString(delta), samples[i]);
        expect_str((label + " object").c_str(), sample_json_str_get(msg, "object"), "llm.utf-8.stream");
        expect_str((label + " finish").c_str(), sample_json_str_get(data, "finish"), "false");
        expect_str((label + " request_id").c_str(), sample_json_str_get(msg, "request_id"), "llm_inference");
        expect_str((label + " work_id").c_str(), sample_json_str_get(msg, "work_id"), "llm.1001");
    }

    // Python json.dumps(ensure_ascii=True) style escape for non-BMP characters.
    std::string msg  = stream_msg("\\uD83D\\uDE00", true);
    std::string data = sample_json_str_get(msg, "data");
    expect_str("stream surrogate raw", sample_json_str_get(data, "delta"), "\\uD83D\\uDE00");
    expect_hex("stream surrogate decoded", sample_unescapeString(sample_json_str_get(data, "delta")), "F09F9880");
    expect_str("stream surrogate finish", sample_json_str_get(data, "finish"), "true");
}

void test_fuzz()
{
    unsigned long long seed = 42;
    auto rnd                = [&seed]() {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (unsigned)(seed >> 33);
    };
    const char alpha[] = "{}[]\",:\\/abfnrtu0123456789ABCDEFabcdef \n\t\x80\xff\x01'x";
    const size_t alen  = sizeof(alpha) - 1;
    const char *keys[] = {"a", "data", "delta", "finish", "object", "work_id"};
    for (int it = 0; it < 20000; ++it) {
        const size_t n = rnd() % 80;
        std::string s;
        s.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            s.push_back(alpha[rnd() % alen]);
        }
        for (const char *key : keys) {
            (void)sample_json_str_get(s, key);
        }
        (void)sample_unescapeString(s);
        (void)sample_unescapeString(s, true);
        std::string out;
        (void)encode_base64(s, out);
    }
    ++g_checks;
}

}  // namespace

int main()
{
    test_issue_regressions();
    test_parser();
    test_unescape();
    test_base64();
    test_stream_integration();
    test_fuzz();

    if (g_failures != 0) {
        std::printf("FAILED: %d of %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: %d checks\n", g_checks);
    return 0;
}

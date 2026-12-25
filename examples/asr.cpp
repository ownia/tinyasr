#include "tinyasr.h"
#include "tinylid.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::uint32_t sample_rate = 16000;
constexpr std::size_t lid_window_samples = 60 * sample_rate;
using Clock = std::chrono::steady_clock;

struct Profile {
    Clock::duration cutting{};
    Clock::duration selecting{};
    Clock::duration loading{};
    Clock::duration transcribing{};
};

double seconds(Clock::duration duration) {
    return std::chrono::duration<double>(duration).count();
}

std::uint16_t le16(const unsigned char *bytes) {
    return static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8));
}

std::uint32_t le32(const unsigned char *bytes) {
    return le16(bytes) | (static_cast<std::uint32_t>(le16(bytes + 2)) << 16);
}

bool read_bytes(std::istream &input, unsigned char *bytes, std::size_t size) {
    return static_cast<bool>(input.read(reinterpret_cast<char *>(bytes),
                                        static_cast<std::streamsize>(size)));
}

std::size_t read_wav_header(std::istream &wav) {
    unsigned char riff[12];
    if (!read_bytes(wav, riff, sizeof riff) || std::memcmp(riff, "RIFF", 4) != 0 ||
        std::memcmp(riff + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("expected a RIFF/WAVE file");
    }

    std::uint64_t remaining = le32(riff + 4);
    if (remaining < 4) {
        throw std::runtime_error("invalid RIFF size");
    }
    remaining -= 4; // The RIFF size includes the "WAVE" tag.

    bool have_format = false;
    unsigned char chunk[8];
    while (remaining >= sizeof chunk && read_bytes(wav, chunk, sizeof chunk)) {
        const auto size = le32(chunk + 4);
        auto skip = static_cast<std::uint64_t>(size) + (size & 1); // Chunks are padded to even sizes.
        remaining -= sizeof chunk;
        if (skip > remaining) {
            throw std::runtime_error("WAV chunk exceeds the RIFF size");
        }
        remaining -= skip;

        if (std::memcmp(chunk, "data", 4) == 0) {
            if (!have_format || size % 2 != 0) {
                throw std::runtime_error("WAV data must follow the fmt chunk and contain whole samples");
            }
            return size / 2;
        }
        if (std::memcmp(chunk, "fmt ", 4) == 0) {
            unsigned char format[16];
            if (size < sizeof format || !read_bytes(wav, format, sizeof format)) {
                throw std::runtime_error("invalid WAV fmt chunk");
            }
            if (le16(format) != 1 || le16(format + 2) != 1 ||
                le32(format + 4) != sample_rate || le16(format + 12) != 2 ||
                le16(format + 14) != 16) {
                throw std::runtime_error("WAV must be 16 kHz mono 16-bit PCM");
            }
            have_format = true;
            skip -= sizeof format;
        }
        if (!wav.seekg(static_cast<std::streamoff>(skip), std::ios::cur)) {
            throw std::runtime_error("could not skip WAV chunk");
        }
    }

    throw std::runtime_error("missing or truncated WAV data chunk");
}

void read_pcm(std::istream &wav, float *pcm, std::size_t count) {
    std::array<unsigned char, 2 * sample_rate> bytes;
    while (count != 0) {
        const auto n = std::min(count, bytes.size() / 2);
        if (!read_bytes(wav, bytes.data(), 2 * n)) {
            throw std::runtime_error("truncated WAV audio");
        }
        for (std::size_t i = 0; i < n; ++i) {
            const std::int32_t sample = le16(bytes.data() + 2 * i);
            pcm[i] = static_cast<float>(sample < 32768 ? sample : sample - 65536) / 32768.0f;
        }
        pcm += n;
        count -= n;
    }
}

std::vector<std::uint8_t> read_model(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("could not open model: " + path.string());
    }

    const auto size = static_cast<std::streamoff>(input.tellg());
    std::vector<std::uint8_t> bytes;
    if (size <= 0 || size > std::numeric_limits<std::streamsize>::max() ||
        static_cast<std::uintmax_t>(size) > bytes.max_size() || !input.seekg(0)) {
        throw std::runtime_error("could not read model: " + path.string());
    }
    bytes.resize(static_cast<std::size_t>(size));
    if (!read_bytes(input, bytes.data(), bytes.size())) {
        throw std::runtime_error("could not read model: " + path.string());
    }
    return bytes;
}

using LidModel = std::unique_ptr<TinylidModel, decltype(&tinylid_free)>;

LidModel load_lid(const std::filesystem::path &vad_path, std::uint32_t threads) {
    const auto lid_path = vad_path.parent_path() / "tinylid.bin";
    const auto lid_bytes = read_model(lid_path);
    LidModel lid(tinylid_load(lid_bytes.data(), lid_bytes.size()), tinylid_free);
    if (!lid) {
        throw std::runtime_error("invalid tinylid model: " + lid_path.string());
    }
    const auto vad_bytes = read_model(vad_path);
    if (tinylid_set_vad(lid.get(), vad_bytes.data(), vad_bytes.size()) != 0) {
        throw std::runtime_error("could not load VAD for tinylid: " + vad_path.string());
    }
    tinylid_set_threads(lid.get(), threads);
    return lid;
}

struct ModelLanguage {
    std::filesystem::path path;
    std::string code;
};

std::string read_language_codes(const std::filesystem::path &path) {
    const auto filename = path.string();
    char err[512] = {};
    const auto size = tinyasr_model_langs_file(filename.c_str(), nullptr, 0, err, sizeof err);
    if (size == 0) {
        throw std::runtime_error("could not read languages from " + filename + ": " + err);
    }

    std::string codes(size, '\0');
    const auto required = tinyasr_model_langs_file(filename.c_str(), codes.data(), codes.size(),
                                                 err, sizeof err);
    if (required == 0) {
        throw std::runtime_error("could not read languages from " + filename + ": " + err);
    }
    if (required > codes.size()) {
        throw std::runtime_error("model language list changed while reading " + filename);
    }
    codes.resize(required - 1);
    return codes;
}

std::vector<ModelLanguage> model_languages(const std::filesystem::path &input, bool directory) {
    std::vector<std::filesystem::path> paths;
    if (directory) {
        for (const auto &entry : std::filesystem::directory_iterator(input)) {
            if (entry.path().extension() == ".tzf" && entry.is_regular_file()) {
                paths.push_back(entry.path());
            }
        }
        if (paths.empty()) {
            throw std::runtime_error("no uncompressed .tzf models found in " + input.string());
        }
        std::sort(paths.begin(), paths.end());
    } else {
        paths.push_back(input);
    }

    std::vector<ModelLanguage> choices;
    for (const auto &path : paths) {
        std::istringstream codes(read_language_codes(path));
        for (std::string code; std::getline(codes, code, ',');) {
            choices.push_back({path, code});
        }
    }
    return choices;
}

std::string language_key(const std::string &code) {
    const auto start = code.find_first_not_of(" \t\r\n\f\v");
    if (start == std::string::npos) {
        return {};
    }
    auto key = code.substr(start, code.find_last_not_of(" \t\r\n\f\v") - start + 1);
    for (auto &ch : key) {
        if (ch == '_') {
            ch = '-';
        } else if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch + ('a' - 'A'));
        }
    }
    return key;
}

const ModelLanguage &model_for_language(const std::vector<ModelLanguage> &choices,
                                        const std::string &language, bool detected) {
    const auto requested = language_key(language);
    const auto base = requested.substr(0, requested.find('-'));
    const ModelLanguage *fallback = nullptr;
    for (const auto &choice : choices) {
        const auto code = language_key(choice.code);
        if (code == requested) {
            return choice;
        }
        // tinylid can return a more specific code than the candidate it matched.
        if (!fallback && (code.substr(0, code.find('-')) == requested || (detected && code == base))) {
            fallback = &choice;
        }
    }
    if (fallback) {
        return *fallback;
    }
    throw std::runtime_error("no ASR model supports language: " + language);
}

std::vector<ModelLanguage> restrict_languages(const std::vector<ModelLanguage> &choices,
                                             const std::string &requested) {
    if (requested.empty() || requested.back() == ',') {
        throw std::runtime_error("--languages needs a comma-separated list of language codes");
    }
    std::vector<ModelLanguage> selected;
    std::istringstream list(requested);
    for (std::string code; std::getline(list, code, ',');) {
        selected.push_back(model_for_language(choices, code, false));
    }
    return selected;
}

std::string candidate_codes(const std::vector<ModelLanguage> &choices) {
    std::string candidates;
    for (const auto &choice : choices) {
        if (!candidates.empty()) {
            candidates += ',';
        }
        candidates += choice.code;
    }
    if (candidates.empty()) {
        throw std::runtime_error("cannot detect language: the ASR model lists no languages");
    }
    return candidates;
}

std::vector<float> preview_pcm(std::istream &wav, std::size_t samples) {
    if (samples == 0) {
        throw std::runtime_error("cannot detect language: WAV contains no audio");
    }
    const auto start = wav.tellg();
    if (start == std::streampos(-1)) {
        throw std::runtime_error("could not locate WAV audio");
    }
    std::vector<float> audio(std::min(samples, lid_window_samples));
    read_pcm(wav, audio.data(), audio.size());
    if (!wav.seekg(start)) {
        throw std::runtime_error("could not rewind WAV audio");
    }
    return audio;
}

std::optional<std::string> detect_language(const TinylidModel *lid, const std::vector<float> &audio,
                                           const std::string &candidates) {
    char language[32] = {};
    const auto result = tinylid_detect(lid, audio.data(), audio.size(), candidates.c_str(),
                                      language, sizeof language, nullptr);
    if (result == 0) {
        return std::nullopt;
    }
    if (result != 1) {
        throw std::runtime_error("tinylid language detection failed");
    }
    return language;
}

bool print_ready(tinyasr_file *file, bool json, std::size_t offset) {
    bool printed = false;
    while (const char *piece = json ? tinyasr_file_next_at(file, offset) : tinyasr_file_next_text(file)) {
        if (*piece == '\0') {
            continue;
        }
        std::cout << piece;
        if (json) {
            std::cout.put('\n');
        }
        if (!std::cout.flush()) {
            throw std::runtime_error("could not write transcription");
        }
        printed = true;
    }
    return printed;
}

using AsrModel = std::unique_ptr<tinyasr_models, decltype(&tinyasr_free)>;

AsrModel load_asr(const std::filesystem::path &asr_path, const std::filesystem::path &vad_path,
                  std::uint32_t threads) {
    char err[512] = {};
    AsrModel models(tinyasr_load_file(asr_path.string().c_str(), vad_path.string().c_str(), err, sizeof err),
                    tinyasr_free);
    if (!models) {
        throw std::runtime_error("could not load models: " + std::string(err) +
                                 " (ASR: " + asr_path.string() + ", VAD: " + vad_path.string() + ")");
    }
    tinyasr_set_threads(models.get(), threads);
    return models;
}

void transcribe(std::istream &wav, std::size_t remaining, const tinyasr_models *models,
                const std::string &language, bool json, std::size_t offset = 0) {
    char err[512] = {};
    const std::unique_ptr<tinyasr_file, decltype(&tinyasr_file_free)> file(
        tinyasr_file_new(models, language.c_str(), 0, err, sizeof err), tinyasr_file_free);
    if (!file) {
        throw std::runtime_error("could not start transcription: " + std::string(err));
    }

    std::array<float, sample_rate> pcm;
    bool printed = false;
    while (remaining != 0) {
        const auto count = std::min(remaining, pcm.size());
        read_pcm(wav, pcm.data(), count);
        tinyasr_file_push(file.get(), pcm.data(), count);
        printed |= print_ready(file.get(), json, offset);
        remaining -= count;
    }
    tinyasr_file_finish(file.get());
    printed |= print_ready(file.get(), json, offset);
    if (!json && printed && !(std::cout << std::endl)) {
        throw std::runtime_error("could not write transcription");
    }
}

std::vector<tinylid_speech_range> scan_turns(std::istream &wav, std::size_t remaining, const TinylidModel *lid) {
    const std::unique_ptr<TinylidSpeechScan, decltype(&tinylid_speech_scan_free)> scan(
        tinylid_speech_scan_new(lid), tinylid_speech_scan_free);
    if (!scan) {
        throw std::runtime_error("could not start speech scan");
    }

    std::array<float, TINYLID_VAD_CHUNK_SAMPLES> pcm;
    std::vector<tinylid_speech_range> turns;
    while (true) {
        const auto count = std::min(remaining, pcm.size());
        read_pcm(wav, pcm.data(), count);
        tinylid_speech_range range;
        const auto result = tinylid_speech_scan_push(scan.get(), pcm.data(), count, &range);
        if (result < 0) {
            throw std::runtime_error("speech scan failed");
        }
        if (result == 1) {
            turns.push_back(range);
        }
        if (count < pcm.size()) {
            return turns;
        }
        remaining -= count;
    }
}

void transcribe_turns(std::istream &wav, std::size_t samples, const std::vector<ModelLanguage> &choices,
                      const std::filesystem::path &vad_path, std::uint32_t threads, bool json, Profile &profile) {
    const auto selecting = Clock::now();
    const auto candidates = candidate_codes(choices);
    const auto lid = load_lid(vad_path, threads);
    const auto audio_start = wav.tellg();
    if (audio_start == std::streampos(-1)) {
        throw std::runtime_error("could not locate WAV audio");
    }
    const auto cutting = Clock::now();
    profile.selecting += cutting - selecting;
    const auto turns = scan_turns(wav, samples, lid.get());
    profile.cutting = Clock::now() - cutting;
    if (turns.empty()) {
        throw std::runtime_error("no speech turns detected in the WAV");
    }

    AsrModel models(nullptr, tinyasr_free);
    std::filesystem::path loaded;
    for (const auto &turn : turns) {
        const auto start = Clock::now();
        if (!wav.seekg(audio_start + 2 * static_cast<std::streamoff>(turn.start))) {
            throw std::runtime_error("could not seek to speech turn");
        }
        const auto count = turn.end - turn.start;
        const auto language = detect_language(lid.get(), preview_pcm(wav, count), candidates);
        const auto from = static_cast<double>(turn.start) / sample_rate;
        if (!language) {
            profile.selecting += Clock::now() - start;
            std::cerr << "Skipping turn at " << from << " s: tinylid could not identify a candidate language\n";
            continue;
        }
        const auto &selected = model_for_language(choices, *language, true);
        profile.selecting += Clock::now() - start;
        std::cerr << std::fixed << std::setprecision(3) << "Turn " << from << " - "
                  << static_cast<double>(turn.end) / sample_rate << " s: "
                  << selected.code << " (" << selected.path.string() << ")\n";
        if (!models || loaded != selected.path) {
            const auto loading = Clock::now();
            models.reset();
            models = load_asr(selected.path, vad_path, threads);
            loaded = selected.path;
            profile.loading += Clock::now() - loading;
        }
        const auto transcribing = Clock::now();
        transcribe(wav, count, models.get(), selected.code, json, turn.start);
        profile.transcribing += Clock::now() - transcribing;
    }
    if (!models) {
        throw std::runtime_error("could not identify a language in any speech turn");
    }
}

} // namespace

int main(int argc, char **argv) {
    bool json = false;
    bool turns = false;
    std::uint32_t threads = 1;
    const char *turn_languages = nullptr;
    const char *requested_language = nullptr;
    const char *vad_override = nullptr;
    int first = 1;
    for (; first < argc; ++first) {
        const std::string_view option(argv[first]);
        if (option == "--") {
            ++first;
            break;
        }
        if (option.empty() || option.front() != '-') {
            break;
        }
        if (option == "--json") {
            json = true;
            continue;
        }
        if (option == "--turns") {
            turns = true;
            continue;
        }
        if (option != "--lang" && option != "--vad" && option != "--languages" && option != "--thread") {
            std::cerr << "unknown option: " << option << '\n';
            return 2;
        }
        const char *value = first + 1 < argc ? argv[first + 1] : "";
        if (*value == '\0' || std::string_view(value).substr(0, 2) == "--") {
            std::cerr << option << " requires a value\n";
            return 2;
        }
        ++first;
        if (option == "--lang") {
            requested_language = value;
        } else if (option == "--vad") {
            vad_override = value;
        } else if (option == "--languages") {
            turn_languages = value;
        } else {
            const auto limit = std::max(1u, std::thread::hardware_concurrency());
            const std::string_view count(value);
            const auto end = count.data() + count.size();
            const auto parsed = std::from_chars(count.data(), end, threads);
            if (parsed.ec != std::errc{} || parsed.ptr != end || threads == 0 || threads > limit) {
                std::cerr << "--thread expects an integer from 1 to " << limit << '\n';
                return 2;
            }
        }
    }
    if (turn_languages && !turns) {
        std::cerr << "--languages requires --turns\n";
        return 2;
    }
    if (requested_language && turns) {
        std::cerr << "--lang cannot be used with --turns; use --languages instead\n";
        return 2;
    }
    if (argc - first != 2) {
        std::cerr << "Usage: " << argv[0] << " [options] <input.wav> <model.tzf|model-dir>\n"
                  << "  --lang <code>        Set a single language (default: auto).\n"
                  << "  --vad <path>         Override silero_vad.onnx in the model directory.\n"
                  << "  --turns              Find speech turns at pauses and detect each turn's language.\n"
                  << "  --languages <codes>  Limit --turns to comma-separated codes (e.g. zh-Hans,en).\n"
                  << "  --thread <n>         Limit threads per model, including the caller (default: 1).\n"
                  << "  --json               Print timestamped words instead of plain text.\n"
                  << "Language detection needs tinylid.bin next to the VAD model.\n";
        return 2;
    }

    try {
        const auto started = Clock::now();
        auto asr_path = std::filesystem::path(argv[first + 1]);
        const bool directory = std::filesystem::is_directory(asr_path);
        const auto vad_path = vad_override
            ? std::filesystem::path(vad_override)
            : (directory ? asr_path : asr_path.parent_path()) / "silero_vad.onnx";
        std::string language = requested_language ? requested_language : "auto";
        const bool automatic = language == "auto";
        std::ifstream wav(argv[first], std::ios::binary);
        if (!wav) {
            throw std::runtime_error("could not open WAV file: " + std::string(argv[first]));
        }
        const auto samples = read_wav_header(wav);
        const double audio_seconds = static_cast<double>(samples) / sample_rate;

        Profile profile;
        const auto selecting = Clock::now();
        if (turns) {
            auto choices = model_languages(asr_path, directory);
            if (turn_languages) {
                choices = restrict_languages(choices, turn_languages);
            }
            profile.selecting = Clock::now() - selecting;
            transcribe_turns(wav, samples, choices, vad_path, threads, json, profile);
        } else {
            if (directory || automatic) {
                const auto choices = model_languages(asr_path, directory);
                if (automatic) {
                    const auto audio = preview_pcm(wav, samples);
                    const auto lid = load_lid(vad_path, threads);
                    const auto detected = detect_language(lid.get(), audio, candidate_codes(choices));
                    if (!detected) {
                        throw std::runtime_error("could not detect language: no speech in the first 60 seconds or no "
                                                 "supported candidate; set a language with --lang");
                    }
                    language = *detected;
                }
                const auto &selected = model_for_language(choices, language, automatic);
                asr_path = selected.path;
                language = selected.code;
                if (automatic) {
                    std::cerr << "Detected language: " << language << '\n';
                }
                if (directory) {
                    std::cerr << "Selected model: " << asr_path.string() << '\n';
                }
            }
            const auto loading = Clock::now();
            profile.selecting = loading - selecting;
            const auto models = load_asr(asr_path, vad_path, threads);
            const auto transcribing = Clock::now();
            profile.loading = transcribing - loading;
            transcribe(wav, samples, models.get(), language, json);
            profile.transcribing = Clock::now() - transcribing;
        }
        const auto finished = Clock::now();
        const double transcription_seconds = seconds(profile.transcribing);

        std::cerr << std::fixed << std::setprecision(3)
                  << "Profiling (wall clock):\n"
                  << "  Thread limit per model: " << threads << '\n'
                  << "  Audio duration: " << audio_seconds << " s\n";
        if (turns) {
            std::cerr << "  Speech segmentation: " << seconds(profile.cutting) << " s\n";
        }
        std::cerr << "  Model selection: " << seconds(profile.selecting) << " s\n"
                  << "  ASR/VAD model load: " << seconds(profile.loading) << " s\n"
                  << "  Transcription: " << transcription_seconds << " s\n"
                  << "  Total: " << seconds(finished - started) << " s\n"
                  << "  RTF: ";
        if (audio_seconds > 0.0) {
            std::cerr << std::setprecision(6) << transcription_seconds / audio_seconds << '\n';
        } else {
            std::cerr << "n/a (empty audio)\n";
        }
    } catch (const std::runtime_error &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

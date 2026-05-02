#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {

struct Config {
    long long samples = 1'000'000;
    long long warmup = 10'000;
    double step_size = 1.0;
    unsigned int seed = 42;
};

double log_target(double x) {
    return -0.5 * x * x;
}

long long parse_long_long(const std::string& name, const char* value) {
    char* end = nullptr;
    long long parsed = std::strtoll(value, &end, 10);
    if (*value == '\0' || *end != '\0' || parsed < 0) {
        throw std::invalid_argument("Invalid non-negative integer for " + name);
    }
    return parsed;
}

double parse_double(const std::string& name, const char* value) {
    char* end = nullptr;
    double parsed = std::strtod(value, &end);
    if (*value == '\0' || *end != '\0' || parsed <= 0.0) {
        throw std::invalid_argument("Invalid positive number for " + name);
    }
    return parsed;
}

unsigned int parse_seed(const std::string& name, const char* value) {
    long long parsed = parse_long_long(name, value);
    if (parsed > static_cast<long long>(std::numeric_limits<unsigned int>::max())) {
        throw std::invalid_argument("Seed is too large");
    }
    return static_cast<unsigned int>(parsed);
}

Config parse_args(int argc, char* argv[]) {
    Config config;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](const std::string& option) -> const char* {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value after " + option);
            }
            return argv[++i];
        };

        if (arg == "--samples" || arg == "-n") {
            config.samples = parse_long_long(arg, require_value(arg));
        } else if (arg == "--warmup") {
            config.warmup = parse_long_long(arg, require_value(arg));
        } else if (arg == "--step" || arg == "--step-size") {
            config.step_size = parse_double(arg, require_value(arg));
        } else if (arg == "--seed") {
            config.seed = parse_seed(arg, require_value(arg));
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage: sim.exe [--samples N] [--warmup N] [--step FLOAT] [--seed N]\n"
                << "\n"
                << "Runs a random-walk Metropolis sampler targeting a standard normal.\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (config.samples <= 0) {
        throw std::invalid_argument("--samples must be greater than 0");
    }

    return config;
}

bool metropolis_step(
    double& x,
    double& current_logp,
    double step_size,
    std::mt19937& rng,
    std::uniform_real_distribution<double>& uniform
) {
    double candidate = x + step_size * ((2.0 * uniform(rng)) - 1.0);
    double candidate_logp = log_target(candidate);
    double log_alpha = candidate_logp - current_logp;

    if (log_alpha >= 0.0 || uniform(rng) < std::exp(log_alpha)) {
        x = candidate;
        current_logp = candidate_logp;
        return true;
    }

    return false;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        Config config = parse_args(argc, argv);

        std::mt19937 rng(config.seed);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);

        double x = 0.0;
        double current_logp = log_target(x);

        for (long long i = 0; i < config.warmup; ++i) {
            metropolis_step(x, current_logp, config.step_size, rng, uniform);
        }

        long long accepted = 0;
        double sum = 0.0;
        double sumsq = 0.0;

        auto start = std::chrono::steady_clock::now();
        for (long long i = 0; i < config.samples; ++i) {
            if (metropolis_step(x, current_logp, config.step_size, rng, uniform)) {
                ++accepted;
            }
            sum += x;
            sumsq += x * x;
        }
        auto end = std::chrono::steady_clock::now();

        std::chrono::duration<double> elapsed = end - start;
        double mean = sum / static_cast<double>(config.samples);
        double variance = (sumsq / static_cast<double>(config.samples)) - (mean * mean);
        double seconds = elapsed.count();

        std::cout << std::fixed << std::setprecision(9);
        std::cout << "language=c++\n";
        std::cout << "samples=" << config.samples << "\n";
        std::cout << "warmup=" << config.warmup << "\n";
        std::cout << "step_size=" << config.step_size << "\n";
        std::cout << "seed=" << config.seed << "\n";
        std::cout << "elapsed_seconds=" << seconds << "\n";
        std::cout << "draws_per_second=" << (static_cast<double>(config.samples) / seconds) << "\n";
        std::cout << "acceptance_rate=" << (static_cast<double>(accepted) / config.samples) << "\n";
        std::cout << "mean=" << mean << "\n";
        std::cout << "variance=" << variance << "\n";
        std::cout << "last_x=" << x << "\n";
    } catch (const std::exception& error) {
        std::cerr << "error=" << error.what() << "\n";
        return 1;
    }

    return 0;
}

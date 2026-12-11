#include <omp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

struct Row {
  double lower;
  double diagonal;
  double upper;
  double rhs;
};

void Eliminate(Row& row, double coefficient, const Row& neighbor,
               double opposite) {
  const double factor = coefficient / neighbor.diagonal;
  row.diagonal -= factor * opposite;
  row.rhs -= factor * neighbor.rhs;
}

void Sweep(std::vector<Row>& rows, std::vector<double>& solution) {
  const int count = static_cast<int>(rows.size());
  for (int i = 1; i < count; ++i) {
    Eliminate(rows[i], rows[i].lower, rows[i - 1], rows[i - 1].upper);
  }
  solution.back() = rows.back().rhs / rows.back().diagonal;
  for (int i = count - 2; i >= 0; --i) {
    solution[i] =
        (rows[i].rhs - rows[i].upper * solution[i + 1]) / rows[i].diagonal;
  }
}

// Rows with indices divisible by twice the current stride survive each level.
void Reduce(std::vector<Row>& rows, std::vector<double>& solution,
            int threads) {
  const int count = static_cast<int>(rows.size());
  int actual_threads = 0;
#pragma omp parallel num_threads(threads) default(none) \
    shared(rows, solution, count, actual_threads)
  {
    int stride = 1;
    for (; stride < count; stride *= 2) {
#pragma omp for schedule(static)
      for (int i = 0; i < count; i += 2 * stride) {
        Row row = rows[i];
        if (i >= stride) {
          const Row& left = rows[i - stride];
          Eliminate(row, row.lower, left, left.upper);
          row.lower *= -left.lower / left.diagonal;
        }
        if (i + stride < count) {
          const Row& right = rows[i + stride];
          Eliminate(row, row.upper, right, right.lower);
          row.upper *= -right.upper / right.diagonal;
        }
        rows[i] = row;
      }
    }
#pragma omp single
    {
      actual_threads = omp_get_num_threads();
      solution[0] = rows[0].rhs / rows[0].diagonal;
    }
    for (stride /= 2; stride >= 1; stride /= 2) {
#pragma omp for schedule(static)
      for (int i = stride; i < count; i += 2 * stride) {
        const Row& row = rows[i];
        double rhs = row.rhs - row.lower * solution[i - stride];
        if (i + stride < count) {
          rhs -= row.upper * solution[i + stride];
        }
        solution[i] = rhs / row.diagonal;
      }
    }
  }
  if (actual_threads != threads) {
    throw std::runtime_error(
        "OpenMP could not provide the requested team size");
  }
}

struct Result {
  std::vector<double> values;
  int iterations;
  double residual;
};

Result Solve(int points, double boundary, int threads) {
  constexpr double kTolerance = 1e-14;
  constexpr int kMaxIterations = 20;
  const double h = 1.0 / (points - 1);
  const double weight = h * h / 12;
  std::vector<double> values(points);
  std::vector<double> exponential(points);
  std::vector<double> correction(points - 2);
  std::vector<Row> rows(points - 2);
  for (int i = 0; i < points; ++i) {
    values[i] = std::lerp(1.0, boundary, i * h);
  }
  values.back() = boundary;

  for (int iteration = 0; iteration <= kMaxIterations; ++iteration) {
    std::transform(values.begin(), values.end(), exponential.begin(),
                   [](double value) { return std::exp(value); });
    double residual = 0.0;
    for (int i = 1; i < points - 1; ++i) {
      const double rhs =
          weight *
              (exponential[i - 1] + 10 * exponential[i] + exponential[i + 1]) -
          ((values[i + 1] - values[i]) - (values[i] - values[i - 1]));
      if (!std::isfinite(rhs)) {
        throw std::runtime_error("Non-finite Numerov residual");
      }
      residual = std::max(residual, std::abs(rhs));
      rows[i - 1] = {i == 1 ? 0.0 : 1 - weight * exponential[i - 1],
                     -2 - 10 * weight * exponential[i],
                     i == points - 2 ? 0.0 : 1 - weight * exponential[i + 1],
                     rhs};
    }
    if (residual <= kTolerance) {
      return {values, iteration, residual};
    }
    if (iteration == kMaxIterations) {
      break;
    }
    if (threads == 0) {
      Sweep(rows, correction);
    } else {
      Reduce(rows, correction, threads);
    }
    for (int i = 1; i < points - 1; ++i) {
      values[i] += correction[i - 1];
    }
  }
  throw std::runtime_error("Newton iteration did not converge");
}

int ParseInt(std::string_view input) {
  int value = 0;
  const auto [end, error] =
      std::from_chars(input.data(), input.data() + input.size(), value);
  if (error != std::errc{} || end != input.data() + input.size()) {
    throw std::invalid_argument("Expected an integer");
  }
  return value;
}

// The continuous solution is 1 - 2 log(g(x)), with g(0) = 1 and
// g'(0) = sqrt(e/2 - k^2). Bisection enforces the right boundary.
double ExactFrequency(double boundary) {
  const double energy = std::exp(1.0) / 2;
  const double target = std::exp((1 - boundary) / 2);
  double lo = 0.0;
  double hi = std::sqrt(energy);
  for (int iteration = 0; iteration < 55; ++iteration) {
    const double k = (lo + hi) / 2;
    const double endpoint =
        std::cos(k) + std::sqrt(energy - k * k) * std::sin(k) / k;
    if (endpoint > target) {
      lo = k;
    } else {
      hi = k;
    }
  }
  return (lo + hi) / 2;
}

double Check(const Result& result, double boundary, int points) {
  const Result reference = Solve(points, boundary, 0);
  const double k = ExactFrequency(boundary);
  const double slope = std::sqrt(std::exp(1.0) / 2 - k * k);
  double error = 0.0;
  for (int i = 0; i < points; ++i) {
    const double x = static_cast<double>(i) / (points - 1);
    const double exact =
        1 - 2 * std::log(std::cos(k * x) + slope * std::sin(k * x) / k);
    if (std::abs(result.values[i] - exact) > 1e-9) {
      throw std::runtime_error("Solution does not match the analytic profile");
    }
    error = std::max(error, std::abs(result.values[i] - reference.values[i]));
  }
  if (error > 1e-9 || result.values.front() != 1.0 ||
      result.values.back() != boundary) {
    throw std::runtime_error(
        "Solution does not match the sequential reference");
  }
  return error;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3 || argc > 4) {
      throw std::invalid_argument(
          "Usage: lab3 POINTS THREADS [--check|--values]");
    }
    const int points = ParseInt(argv[1]);
    const int threads = ParseInt(argv[2]);
    const std::string_view mode = argc == 4 ? argv[3] : "";
    if (points < 400 || points > 4000 || threads < 0 || threads > 4 ||
        (mode != "" && mode != "--check" && mode != "--values")) {
      throw std::invalid_argument(
          "Expected 400..4000 points, 0..4 threads and --check or --values");
    }
    omp_set_dynamic(0);
    std::cout << std::setprecision(17);
    if (mode == "--values") {
      std::cout << "points,b,x,y\n";
    } else {
      std::cout << "points,threads,b,iterations,residual,seconds";
      if (mode == "--check") {
        std::cout << ",max_difference";
      }
      std::cout << '\n';
    }
    for (int tenth = 0; tenth <= 10; ++tenth) {
      const double boundary = tenth / 10.0;
      const double start = omp_get_wtime();
      const Result result = Solve(points, boundary, threads);
      const double seconds = omp_get_wtime() - start;
      if (mode == "--values") {
        for (int i = 0; i < points; ++i) {
          std::cout << points << ',' << boundary << ','
                    << static_cast<double>(i) / (points - 1) << ','
                    << result.values[i] << '\n';
        }
      } else {
        std::cout << points << ',' << threads << ',' << boundary << ','
                  << result.iterations << ',' << result.residual << ','
                  << seconds;
        if (mode == "--check") {
          std::cout << ',' << Check(result, boundary, points);
        }
        std::cout << '\n';
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

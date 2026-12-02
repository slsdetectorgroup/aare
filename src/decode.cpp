// SPDX-License-Identifier: MPL-2.0
#include "aare/decode.hpp"
#include <cmath>
#include <cstring>
#include <fmt/format.h>
namespace aare {

uint16_t adc_sar_05_06_07_08decode64to16(uint64_t input) {

    // we want bits 29,17,28,18,31,21,27,20,24,23,25,22 and then pad to 16
    uint16_t output = 0;
    output |= ((input >> 22) & 1) << 11;
    output |= ((input >> 25) & 1) << 10;
    output |= ((input >> 23) & 1) << 9;
    output |= ((input >> 24) & 1) << 8;
    output |= ((input >> 20) & 1) << 7;
    output |= ((input >> 27) & 1) << 6;
    output |= ((input >> 21) & 1) << 5;
    output |= ((input >> 31) & 1) << 4;
    output |= ((input >> 18) & 1) << 3;
    output |= ((input >> 28) & 1) << 2;
    output |= ((input >> 17) & 1) << 1;
    output |= ((input >> 29) & 1) << 0;
    return output;
}

void adc_sar_05_06_07_08decode64to16(NDView<uint64_t, 2> input,
                                     NDView<uint16_t, 2> output) {
    if (input.shape() != output.shape()) {
        throw std::invalid_argument(LOCATION +
                                    " input and output shapes must match");
    }

    for (ssize_t i = 0; i < input.shape(0); i++) {
        for (ssize_t j = 0; j < input.shape(1); j++) {
            output(i, j) = adc_sar_05_06_07_08decode64to16(input(i, j));
        }
    }
}

uint16_t adc_sar_05_decode64to16(uint64_t input) {

    // we want bits 29,19,28,18,31,21,27,20,24,23,25,22 and then pad to 16
    uint16_t output = 0;
    output |= ((input >> 22) & 1) << 11;
    output |= ((input >> 25) & 1) << 10;
    output |= ((input >> 23) & 1) << 9;
    output |= ((input >> 24) & 1) << 8;
    output |= ((input >> 20) & 1) << 7;
    output |= ((input >> 27) & 1) << 6;
    output |= ((input >> 21) & 1) << 5;
    output |= ((input >> 31) & 1) << 4;
    output |= ((input >> 18) & 1) << 3;
    output |= ((input >> 28) & 1) << 2;
    output |= ((input >> 19) & 1) << 1;
    output |= ((input >> 29) & 1) << 0;
    return output;
}

void adc_sar_05_decode64to16(NDView<uint64_t, 2> input,
                             NDView<uint16_t, 2> output) {
    if (input.shape() != output.shape()) {
        throw std::invalid_argument(LOCATION +
                                    " input and output shapes must match");
    }

    for (ssize_t i = 0; i < input.shape(0); i++) {
        for (ssize_t j = 0; j < input.shape(1); j++) {
            output(i, j) = adc_sar_05_decode64to16(input(i, j));
        }
    }
}

uint16_t adc_sar_04_decode64to16(uint64_t input) {

    // bit_map = array([15,17,19,21,23,4,6,8,10,12,14,16] LSB->MSB
    uint16_t output = 0;
    output |= ((input >> 16) & 1) << 11;
    output |= ((input >> 14) & 1) << 10;
    output |= ((input >> 12) & 1) << 9;
    output |= ((input >> 10) & 1) << 8;
    output |= ((input >> 8) & 1) << 7;
    output |= ((input >> 6) & 1) << 6;
    output |= ((input >> 4) & 1) << 5;
    output |= ((input >> 23) & 1) << 4;
    output |= ((input >> 21) & 1) << 3;
    output |= ((input >> 19) & 1) << 2;
    output |= ((input >> 17) & 1) << 1;
    output |= ((input >> 15) & 1) << 0;
    return output;
}

void adc_sar_04_decode64to16(NDView<uint64_t, 2> input,
                             NDView<uint16_t, 2> output) {
    if (input.shape() != output.shape()) {
        throw std::invalid_argument(LOCATION +
                                    " input and output shapes must match");
    }
    for (ssize_t i = 0; i < input.shape(0); i++) {
        for (ssize_t j = 0; j < input.shape(1); j++) {
            output(i, j) = adc_sar_04_decode64to16(input(i, j));
        }
    }
}

namespace {

constexpr ssize_t bytes_per_word = sizeof(uint64_t);

// Shared loop for the byte-buffer overloads. Words are copied out with
// memcpy so the input does not need to be aligned to 8 bytes.
template <uint16_t (*decode_word)(uint64_t)>
void decode64to16_from_bytes(NDView<const uint8_t, 2> input,
                             NDView<uint16_t, 2> output) {
    if (input.shape(1) % bytes_per_word != 0) {
        throw std::invalid_argument(
            fmt::format("{} input row length of {} bytes is not a multiple "
                        "of {}",
                        LOCATION, input.shape(1), bytes_per_word));
    }
    if (input.shape(0) != output.shape(0) ||
        input.shape(1) / bytes_per_word != output.shape(1)) {
        throw std::invalid_argument(fmt::format(
            "{} output shape must be ({}, {}) for an input of "
            "shape ({}, {})",
            LOCATION, input.shape(0), input.shape(1) / bytes_per_word,
            output.shape(0), output.shape(1)));
    }

    for (ssize_t i = 0; i < output.shape(0); ++i) {
        const uint8_t *row = input.data() + i * input.shape(1);
        for (ssize_t j = 0; j < output.shape(1); ++j) {
            uint64_t word{};
            std::memcpy(&word, row + j * bytes_per_word, sizeof(word));
            output(i, j) = decode_word(word);
        }
    }
}

} // namespace

void adc_sar_05_06_07_08decode64to16(NDView<const uint8_t, 2> input,
                                     NDView<uint16_t, 2> output) {
    decode64to16_from_bytes<adc_sar_05_06_07_08decode64to16>(input, output);
}

void adc_sar_05_decode64to16(NDView<const uint8_t, 2> input,
                             NDView<uint16_t, 2> output) {
    decode64to16_from_bytes<adc_sar_05_decode64to16>(input, output);
}

void adc_sar_04_decode64to16(NDView<const uint8_t, 2> input,
                             NDView<uint16_t, 2> output) {
    decode64to16_from_bytes<adc_sar_04_decode64to16>(input, output);
}

double apply_custom_weights(uint16_t input, const NDView<double, 1> weights) {
    if (weights.size() > 16) {
        throw std::invalid_argument(
            "weights size must be less than or equal to 16");
    }

    double result = 0.0;
    for (ssize_t i = 0; i < weights.size(); ++i) {
        result += ((input >> i) & 1) * std::pow(weights[i], i);
    }
    return result;
}

void apply_custom_weights(NDView<uint16_t, 1> input, NDView<double, 1> output,
                          const NDView<double, 1> weights) {
    if (input.shape() != output.shape()) {
        throw std::invalid_argument(LOCATION +
                                    " input and output shapes must match");
    }

    // Calculate weights to avoid repeatedly calling std::pow
    std::vector<double> weights_powers(weights.size());
    for (ssize_t i = 0; i < weights.size(); ++i) {
        weights_powers[i] = std::pow(weights[i], i);
    }

    // Apply custom weights to each element in the input array
    for (ssize_t i = 0; i < input.shape(0); i++) {
        double result = 0.0;
        for (size_t bit_index = 0; bit_index < weights_powers.size();
             ++bit_index) {
            result += ((input(i) >> bit_index) & 1) * weights_powers[bit_index];
        }
        output(i) = result;
    }
}

uint32_t mask32to24bits(uint32_t input, BitOffset offset) {
    constexpr uint32_t mask24bits{0xFFFFFF};
    return (input >> offset.value()) & mask24bits;
}

void expand4to8bit(NDView<const uint8_t, 1> input, NDView<uint8_t, 1> output) {

    if (2 * input.size() != output.size())
        throw std::runtime_error(
            fmt::format("Mismatch between input and output size. Input "
                        "size of {} requires an output of at least {} "
                        "bytes. Called with input size: {} output size: {}",
                        LOCATION, input.size(), 2 * input.size(), input.size(),
                        output.size()));

    // Local pointers: a store to uint8_t may alias the members of the views,
    // which then have to be reloaded every iteration and block vectorization.
    const uint8_t *in = input.data();
    uint8_t *out = output.data();

    // assumes little-endian
    for (ssize_t i = 0, n = input.size(); i < n; ++i) {
        const uint8_t val = in[i];
        out[2 * i] = (val & 0x0F);
        out[2 * i + 1] = (val & 0xF0) >> 4;
    }
}

void expand24to32bit(NDView<const uint8_t, 1> input, NDView<uint32_t, 1> output,
                     BitOffset bit_offset) {

    ssize_t bytes_per_channel = 3; // 24bit
    ssize_t min_input_size = output.size() * bytes_per_channel;

    // if we have an offset we need one more byte in the input data
    if (bit_offset.value())
        min_input_size += 1;

    if (input.size() < min_input_size)
        throw std::runtime_error(fmt::format(
            "{} Mismatch between input and output size. Output "
            "size of {} with bit offset {} requires an input of at least {} "
            "bytes. Called with input size: {} output size: {}",
            LOCATION, output.size(), bit_offset.value(), min_input_size,
            input.size(), output.size()));

    auto *in = input.data();

    if (bit_offset.value()) {
        // If there is a bit_offset we copy 4 bytes and then
        // mask out the correct ones.
        for (auto &v : output) {
            uint32_t val{};
            std::memcpy(&val, in, sizeof(val));
            v = mask32to24bits(val, bit_offset);
            in += bytes_per_channel;
        }
    } else {
        // If there is no offset we can directly copy the bits
        // without masking
        for (auto &v : output) {
            uint32_t val{};
            std::memcpy(&val, in, 3);
            v = val;
            in += bytes_per_channel;
        }
    }
}

} // namespace aare

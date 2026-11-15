#include <iostream>
#include <stdlib.h>

std::tuple<float, float> calc_mean_std(std::vector<float> vec) {
    if ((float) vec.size() > 1) {
        float mean = 0;
        for (auto val: vec) {
            mean += val;
        }
        mean /= (float) vec.size();

        float std = 0;
        std::for_each(std::begin(vec), std::end(vec), [&](const float d) {
            std += (d - mean) * (d - mean);
        });
        return std::make_tuple(mean, sqrt(std / ((float) vec.size() - 1)));
    } else if ((float) vec.size() > 0) {
        return std::make_tuple(vec.at(0), 0);
    } else {
        return std::make_tuple(0, 0);
    }
}

float calc_std(std::vector<float> &vec) {
    if (vec.size() > 1) {
        float mean = 0;
        for (auto val: vec) {
            mean += val;
        }
        mean /= (float) vec.size();

        float std = 0;
        std::for_each(std::begin(vec), std::end(vec), [&](const float d) {
            std += (d - mean) * (d - mean);
        });
        return sqrt(std / ((float) vec.size() - 1));   // sample standard deviation
    }
    return 0;
}

float calc_mean(std::vector<float> &vec) {
    if ((float) vec.size() > 0) {
        float mean = 0;
        for (auto val: vec) {
            mean += val;
        }
        mean /= (float) vec.size();

        return mean;
    }
    return 0;
}
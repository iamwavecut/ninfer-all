#pragma once
#include "model.h"

namespace desktop {
struct Device {
    int ordinal;
    string name;
    int architecture;
    unsigned backends = 0;

    string number() const { return std::to_string(ordinal); }

    string label() const { return "GPU " + number() + "   ·   " + name; }
};

struct Inventory {
    int driver = 0;
    std::vector<Device> devices;
    string issue;
};

Inventory detectDevices();
Inventory compatibleDevices(Inventory, const fs::path& server, const string& backend);
} // namespace desktop

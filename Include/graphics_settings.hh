#pragma once

#include <cstdint>

enum class QualityPreset : int {
    Low = 0,
    Medium,
    High,
    Ultra,
    Custom
};

struct GraphicsSettings {
    QualityPreset preset = QualityPreset::High;

    // 1. Affichage
    bool fullscreen = false;
    bool vsync = true;
    int resolutionIndex = 0;

    // 2. Résolution de rendu cible en mode Modulaire (0 = Natif, sinon hauteur ex. 1080, 1440, 720)
    uint32_t targetRenderHeight = 0;

    // 3. Qualité Ray-Tracing (temps réel via UBO)
    float reflectionRoughnessCutoff = 0.72f; // ex. Low: 0.35, Med: 0.55, High: 0.72, Ultra: 0.90
    float giMaxDistance = 50.0f;             // ex. Low: 15.0, Med: 30.0, High: 50.0, Ultra: 80.0
    uint32_t maxLocalLights = 10;            // ex. Low: 2, Med: 4, High: 8, Ultra: 10
    bool fullResReflections = false;         // forcé à true si DLSS ou Ultra
};
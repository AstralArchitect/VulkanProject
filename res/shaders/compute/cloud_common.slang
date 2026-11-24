static const float CLOUD_COVERAGE = 0.55;
static const float CLOUD_PLANET_RADIUS = 12000.0;
static const float CLOUD_H_MIN = 90.0;
static const float CLOUD_H_MAX = 230.0;

float remap(float val, float oldMin, float oldMax, float newMin, float newMax) {
    return newMin + (val - oldMin) / max(oldMax - oldMin, 0.0001) * (newMax - newMin);
}

// Conservé pour compatibilité (notamment avec calculateStars dans sky_prefilter.slang)
float hash31(float3 p) {
    p = frac(p * float3(443.897, 441.423, 437.195));
    p += dot(p, p.yzx + 19.19);
    return frac((p.x + p.y) * p.z);
}

float3 hash33(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.xxy + p.yxx) * p.zyx);
}

// Bruit de Perlin 3D à gradients (interpolation quintique C2 sans artefacts de grille)
float perlinNoise3D(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    float3 g000 = hash33(i + float3(0.0, 0.0, 0.0)) * 2.0 - 1.0;
    float3 g100 = hash33(i + float3(1.0, 0.0, 0.0)) * 2.0 - 1.0;
    float3 g010 = hash33(i + float3(0.0, 1.0, 0.0)) * 2.0 - 1.0;
    float3 g110 = hash33(i + float3(1.0, 1.0, 0.0)) * 2.0 - 1.0;
    float3 g001 = hash33(i + float3(0.0, 0.0, 1.0)) * 2.0 - 1.0;
    float3 g101 = hash33(i + float3(1.0, 0.0, 1.0)) * 2.0 - 1.0;
    float3 g011 = hash33(i + float3(0.0, 1.0, 1.0)) * 2.0 - 1.0;
    float3 g111 = hash33(i + float3(1.0, 1.0, 1.0)) * 2.0 - 1.0;

    float n000 = dot(g000, f - float3(0.0, 0.0, 0.0));
    float n100 = dot(g100, f - float3(1.0, 0.0, 0.0));
    float n010 = dot(g010, f - float3(0.0, 1.0, 0.0));
    float n110 = dot(g110, f - float3(1.0, 1.0, 0.0));
    float n001 = dot(g001, f - float3(0.0, 0.0, 1.0));
    float n101 = dot(g101, f - float3(1.0, 0.0, 1.0));
    float n011 = dot(g011, f - float3(0.0, 1.0, 1.0));
    float n111 = dot(g111, f - float3(1.0, 1.0, 1.0));

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);

    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);

    return saturate(lerp(nxy0, nxy1, u.z) * 0.75 + 0.5);
}

// Bruit cellulaire de Worley 3D inversé (1.0 au coeur des bulles, 0.0 dans les creux -> aspect chou-fleur)
float worleyNoise3D(float3 p) {
    float3 baseCell = floor(p - 0.5);
    float minDistSq = 4.0;

    [unroll]
    for (int z = 0; z <= 1; ++z) {
        [unroll]
        for (int y = 0; y <= 1; ++y) {
            [unroll]
            for (int x = 0; x <= 1; ++x) {
                float3 cell = baseCell + float3(x, y, z);
                float3 jitter = (hash33(cell) - 0.5) * 0.65;
                float3 featurePoint = cell + 0.5 + jitter;
                float3 diff = p - featurePoint;
                minDistSq = min(minDistSq, dot(diff, diff));
            }
        }
    }

    return saturate(1.0 - sqrt(minDistSq));
}

float perlinFbm3D(float3 p) {
    const float3x3 rot = float3x3(
         0.00,  0.80,  0.60,
        -0.80,  0.36, -0.48,
        -0.60, -0.48,  0.64
    );

    float val = 0.0;
    val += 0.55 * perlinNoise3D(p); p = mul(rot, p) * 2.02;
    val += 0.30 * perlinNoise3D(p); p = mul(rot, p) * 2.03;
    val += 0.15 * perlinNoise3D(p);
    return val;
}

float worleyFbm3D(float3 p) {
    const float3x3 rot = float3x3(
         0.00,  0.80,  0.60,
        -0.80,  0.36, -0.48,
        -0.60, -0.48,  0.64
    );

    float w0 = worleyNoise3D(p); p = mul(rot, p) * 2.05;
    float w1 = worleyNoise3D(p); p = mul(rot, p) * 2.03;
    float w2 = worleyNoise3D(p);
    return w0 * 0.625 + w1 * 0.25 + w2 * 0.125;
}

// Altitude exacte au-dessus de la sphère planétaire (formule sans perte de précision float32)
float cloudShellAltitude(float3 pos) {
    float Rp = CLOUD_PLANET_RADIUS;
    float r = sqrt(pos.x * pos.x + pos.z * pos.z + (pos.y + Rp) * (pos.y + Rp));
    return (pos.x * pos.x + pos.z * pos.z + pos.y * pos.y + 2.0 * Rp * pos.y) / (r + Rp);
}

// Intersection rayon / calotte sphérique d'altitude H au-dessus d'une planète de rayon Rp
float intersectCloudSphere(float3 rayOrigin, float3 rayDir, float altitude) {
    float Rp = CLOUD_PLANET_RADIUS;
    float b = rayOrigin.x * rayDir.x + rayOrigin.z * rayDir.z + (rayOrigin.y + Rp) * rayDir.y;
    float c = dot(rayOrigin, rayOrigin) + 2.0 * Rp * (rayOrigin.y - altitude) - altitude * altitude;
    float disc = b * b - c;
    if (disc < 0.0) return -1.0;
    return -b + sqrt(disc);
}

// Carte météo 2D grande échelle : module la couverture locale et la hauteur des tours de cumulus
float2 sampleCloudWeather(float2 xz, float time) {
    float2 wind2D = float2(time * 2.5, time * 1.1);
    float3 wp = float3((xz + wind2D) * 0.0014, 0.35);
    float w0 = perlinNoise3D(wp);
    float w1 = perlinNoise3D(wp * 2.3 + float3(7.1, 3.4, 1.9));
    float macro = w0 * 0.65 + w1 * 0.35;

    float localCoverage = saturate(CLOUD_COVERAGE + (macro - 0.5) * 0.65);
    float towerHeight = lerp(0.55, 1.0, smoothstep(0.35, 0.75, w0));
    return float2(localCoverage, towerHeight);
}

// Modèle Nubis (Horizon Zero Dawn - Schneider & Vos) : Perlin-Worley + érosion Worley haute fréquence
float sampleCloudDensity(float3 pos, float time, bool cheap) {
    float alt = cloudShellAltitude(pos);
    if (alt <= CLOUD_H_MIN || alt >= CLOUD_H_MAX) return 0.0;

    float h = saturate((alt - CLOUD_H_MIN) / (CLOUD_H_MAX - CLOUD_H_MIN));

    float2 weather = sampleCloudWeather(pos.xz, time);
    float coverage = weather.x;
    float topHeight = weather.y;
    if (coverage <= 0.05 || h >= topHeight) return 0.0;

    // Profil vertical d'un Cumulus : base plate arrondie et dômes bourgeonnants en altitude
    float bottomGrad = smoothstep(0.0, 0.10, h);
    float topGrad = smoothstep(topHeight, topHeight * 0.42, h);
    float heightGradient = bottomGrad * topGrad;
    if (heightGradient <= 0.001) return 0.0;

    // Déplacement par le vent + léger cisaillement en altitude (wind shear)
    float3 wind = float3(time * 2.5, 0.0, time * 1.1) + float3(h * 14.0, 0.0, h * 5.0);
    float3 baseUVW = (pos + wind) * 0.0085;

    // 1. Forme de base Perlin-Worley (creuse le Perlin avec les cellules de Worley)
    float perlinBase = perlinFbm3D(baseUVW);
    float worleyBase = worleyNoise3D(baseUVW * 1.35) * 0.65 + worleyNoise3D(baseUVW * 2.8) * 0.35;
    float perlinWorley = saturate(remap(perlinBase, (1.0 - worleyBase) * 0.62, 1.0, 0.0, 1.0));

    float baseCloud = perlinWorley * heightGradient;
    float shapedCloud = saturate(remap(baseCloud, 1.0 - coverage, 1.0, 0.0, 1.0)) * coverage;

    if (shapedCloud <= 0.001) return 0.0;
    if (cheap) return shapedCloud;

    // 2. Érosion haute fréquence par FBM de Worley 3D (détails cotonneux et bords déchirés)
    float3 detailWind = float3(time * 3.4, -time * 0.6, time * 1.6);
    float detailWorley = worleyFbm3D((pos + detailWind) * 0.038);

    // Fibres effilochées à la base, choux-fleurs arrondis vers le sommet (Schneider 2015)
    float detailModifier = lerp(detailWorley, 1.0 - detailWorley, saturate(h * 3.5));
    float detailErode = detailModifier * 0.32 * (1.0 - shapedCloud * 0.65);

    return saturate(remap(shapedCloud, detailErode, 1.0, 0.0, 1.0));
}

float sampleCloudDensity(float3 pos, float time) {
    return sampleCloudDensity(pos, time, false);
}

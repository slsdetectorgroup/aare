#pragma once
#include "aare/StrixelPixelRemapping/StrixelPixelRemapDefs.hpp"

namespace aare::remap::config::jungfrau {

// Note: designated initializers (commented) only in C++20

/************************************
 * Default strixel geometries
 ************************************/

/// @brief Strixel geometry for 25 µm pitch strixels on iLGAD sensors
/// (multiplicity = 3)
inline constexpr defs::GroupStrixelGeometry StrxP25{3,     // .multiplicity = 3,
                                                    25.0}; //.pitch_um = 25.0};
/// @brief Strixel geometry for 15 µm pitch strixels on iLGAD sensors
/// (multiplicity = 5)
inline constexpr defs::GroupStrixelGeometry StrxP15{5,     //.multiplicity = 5,
                                                    15.0}; //.pitch_um = 15.0};
/// @brief Strixel geometry for 18.75 µm pitch strixels on iLGAD sensors
/// (multiplicity = 4)
inline constexpr defs::GroupStrixelGeometry StrxP18{
    4,      //.multiplicity = 4,
    18.75}; //.pitch_um = 18.75};

/// @brief Strixel geometry for 37.5 µm pitch strixels on iLGAD sensors
/// (multiplicity = 2)
inline constexpr defs::GroupStrixelGeometry StrxP37{2,     //.multiplicity = 2,
                                                    37.5}; //.pitch_um = 37.5};

/************************************
 * Default sensor placements
 ************************************/

/// @brief Placement of the 2x2cm iLGAD sensor on the second chip (Chip1) of the
/// Jungfrau module, with no rotation applied.
inline constexpr defs::SensorModulePlacement Chip1{
    {256, 511, 0, 255},        //.placement_on_module{256, 511, 0, 255},
    defs::Rotation::Identity}; //.rotation = defs::Rotation::Identity};

/// @brief Placement of the 2x2cm iLGAD sensor on the seventh chip (Chip6) of
/// the Jungfrau module, with a 180-degree rotation applied.
inline constexpr defs::SensorModulePlacement Chip6{
    {512, 767, 256, 511},       //.placement_on_module{512, 767, 256, 511},
    defs::Rotation::Rotate180}; //.rotation = defs::Rotation::Rotate180};

/// @brief Placement of the 4x4cm iLGAD sensor on the quad
/// (Chip1+Chip2+Chip5+Chip6) of the Jungfrau module, with no rotation applied.
inline constexpr defs::SensorModulePlacement Quad{
    {256, 767, 0, 511},        //.placement_on_module{256, 767, 0, 511},
    defs::Rotation::Identity}; //.rotation = defs::Rotation::Identity};

/************************************
 * Single chip, multi-pitch, iLGAD
 ************************************/

/// @brief Pixel geometry of the 2x2 cm iLGAD sensor
inline constexpr defs::SensorPixelGeometry SingleChipMP_iLGAD_pix{
    256, 256, {9, 9}};
// .num_pix_x = 256, .num_pix_y = 256, .guardring = {.x = 9, .y = 9}};

/// @brief Strixel group of 25 µm pitch strixels on the 2x2 cm iLGAD sensor
inline constexpr defs::GroupConfig SingleChipMP_iLGAD_P25{
    StrxP25, //.strixel = StrxP25,
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {SingleChipMP_iLGAD_pix.guardring.x + 1, // 10
     SingleChipMP_iLGAD_pix.num_pix_x - SingleChipMP_iLGAD_pix.guardring.x -
         1,                                        // 246
     SingleChipMP_iLGAD_pix.guardring.y,           // 9
     (SingleChipMP_iLGAD_pix.num_pix_y / 4) - 1}}; // 63
/* Number of strixel columns: 79
 * Number of strixel rows: 165
 ********************************/

/// @brief Strixel group of 15 µm pitch strixels on the 2x2 cm iLGAD sensor
inline constexpr defs::GroupConfig SingleChipMP_iLGAD_P15{
    StrxP15, // .strixel
    {defs::ModuloOrdering::Forward},
    //.placement_on_sensor
    {SingleChipMP_iLGAD_pix.guardring.x + 3, // 12
     SingleChipMP_iLGAD_pix.num_pix_x - SingleChipMP_iLGAD_pix.guardring.x -
         1,                                            // 246
     SingleChipMP_iLGAD_pix.num_pix_y / 4,             // 64
     (SingleChipMP_iLGAD_pix.num_pix_y / 4) * 2 - 1}}; // 127
/* Number of strixel columns: 47
 * Number of strixel rows: 320
 ********************************/

/// @brief Strixel group of 18.75 µm pitch strixels on the 2x2 cm iLGAD sensor
inline constexpr defs::GroupConfig SingleChipMP_iLGAD_P18{
    StrxP18, // .strixel =
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {SingleChipMP_iLGAD_pix.guardring.x + 2, // 11
     SingleChipMP_iLGAD_pix.num_pix_x - SingleChipMP_iLGAD_pix.guardring.x -
         1,                                      // 246
     (SingleChipMP_iLGAD_pix.num_pix_y / 4) * 2, // 128
     SingleChipMP_iLGAD_pix.num_pix_y - SingleChipMP_iLGAD_pix.guardring.y -
         1}}; // 246
/* Number of strixel columns: 59
 * Number of strixel rows: 476
 ********************************/

/// @brief Sensor configuration of the 2x2 cm iLGAD sensor with all strixel
/// groups
inline constexpr defs::SensorConfig<3> SingleChipMP_iLGAD{
    SingleChipMP_iLGAD_pix, //.pixel =
    // .group_configs =
    {SingleChipMP_iLGAD_P25, SingleChipMP_iLGAD_P15, SingleChipMP_iLGAD_P18}};

/************************************
 * Single chip, multi-pitch, Thin Entrance Window (TEW)
 ************************************/
/// @brief Pixel geometry of the 2x2 cm TEW sensors with no guard ring.
inline constexpr defs::SensorPixelGeometry SingleChipMP_TEW_pix{
    256, 256, {0, 0}};
// .num_pix_x = 256, .num_pix_y = 256, .guardring = {.x = 0, .y = 0}};

/// @brief Strixel group of 25 µm pitch strixels on the 2x2 cm TEW sensor
inline constexpr defs::GroupConfig SingleChipMP_TEW_P25{
    StrxP25, //.strixel =
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {SingleChipMP_TEW_pix.guardring.x + 1, // 1
     SingleChipMP_TEW_pix.num_pix_x - SingleChipMP_TEW_pix.guardring.x -
         1,                                      // 255
     SingleChipMP_TEW_pix.guardring.y,           // 0
     (SingleChipMP_TEW_pix.num_pix_y / 4) - 1}}; // 63
/* Number of strixel columns: 85
 * Number of strixel rows: 192
 ********************************/

/// @brief Strixel group of 15 µm pitch strixels on the 2x2 cm TEW sensor
inline constexpr defs::GroupConfig SingleChipMP_TEW_P15{
    StrxP15, //.strixel =
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {SingleChipMP_TEW_pix.guardring.x + 1, // 1
     SingleChipMP_TEW_pix.num_pix_x - SingleChipMP_TEW_pix.guardring.x -
         1,                                          // 255
     SingleChipMP_TEW_pix.num_pix_y / 4,             // 64
     (SingleChipMP_TEW_pix.num_pix_y / 4) * 2 - 1}}; // 127
/* Number of strixel columns: 51
 * Number of strixel rows: 320
 ********************************/

/// @brief Strixel group of 18.75 µm pitch strixels on the 2x2 cm TEW sensor
inline constexpr defs::GroupConfig SingleChipMP_TEW_P18{
    StrxP18, //.strixel =
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {SingleChipMP_TEW_pix.guardring.x, // 0
     SingleChipMP_TEW_pix.num_pix_x - SingleChipMP_TEW_pix.guardring.x -
         1,                                    // 255
     (SingleChipMP_TEW_pix.num_pix_y / 4) * 2, // 128
     SingleChipMP_TEW_pix.num_pix_y - SingleChipMP_TEW_pix.guardring.y -
         1}}; // 255
/* Number of strixel columns: 64
 * Number of strixel rows: 512
 ********************************/

/// @brief Sensor configuration of the 2x2 cm TEW sensor with all strixel groups
inline constexpr defs::SensorConfig<3> SingleChipMP_TEW{
    SingleChipMP_TEW_pix, //.pixel =
    // .group_configs
    {SingleChipMP_TEW_P25, SingleChipMP_TEW_P15, SingleChipMP_TEW_P18}};

/************************************
 * Quad, 25 um, iLGAD
 ************************************/

/// @brief Pixel geometry of the 4x4 cm iLGAD sensor
inline constexpr defs::SensorPixelGeometry Quad_iLGAD_pix{512, 512, {9, 9}};
// .num_pix_x = 512, .num_pix_y = 512, .guardring = {.x = 9, .y = 9}};

inline constexpr size_t Quad_iLGAD_strixel_gap_rows = 12;

/// @brief Strixel group of 25 µm pitch strixels located on the bottom half of
/// 4x4 cm iLGAD sensor
inline constexpr defs::GroupConfig Quad_iLGAD_bottomhalf{
    StrxP25, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad_iLGAD_pix.guardring.x + 2,                            // 11
     Quad_iLGAD_pix.num_pix_x - Quad_iLGAD_pix.guardring.x - 1, // 502
     Quad_iLGAD_pix.guardring.y,                                // 9
     (Quad_iLGAD_pix.num_pix_y / 2) - 2}};                      // 254

/// @brief Strixel group of 25 µm pitch strixels located on the top half of 4x4
/// cm iLGAD sensor
inline constexpr defs::GroupConfig Quad_iLGAD_tophalf{
    StrxP25,                         //.strixel =
    {defs::ModuloOrdering::Reverse}, //.routing =
    // .placement_on_sensor
    {Quad_iLGAD_pix.guardring.x + 2,                              // 11
     Quad_iLGAD_pix.num_pix_x - Quad_iLGAD_pix.guardring.x - 1,   // 502
     Quad_iLGAD_pix.num_pix_y / 2 + 1,                            // 257
     Quad_iLGAD_pix.num_pix_y - Quad_iLGAD_pix.guardring.y - 1}}; // 502

/// @brief Sensor configuration of the 4x4 cm iLGAD sensor with all strixel
/// groups
inline constexpr defs::SensorConfig<2> Quad_iLGAD{
    Quad_iLGAD_pix, //.pixel =
    // .group_configs
    {Quad_iLGAD_bottomhalf, Quad_iLGAD_tophalf}};

/************************************
 * Quad, two 1x2 chip iLGAD sensors side by side, 25 um (2026 layout)
 ************************************/

/* Two identical iLGAD sensors share the quad (Chip1+Chip2+Chip5+Chip6):
 * - left sensor: Chip1 (top) + Chip5 (bottom) -> quad columns   0..255
 * - right sensor: Chip2 (top) + Chip6 (bottom) -> quad columns 256..511
 * Each sensor is one chip wide (256 pixels) and two chips high (512 pixels).
 * The sensor is split in a bottom and a top half at the chip boundary. The
 * two pixel rows at the chip boundary (255 and 256) are not used.
 *
 * Group coordinates are given in the quad's coordinate system (0..511 in x
 * and y), the same convention as `Quad_iLGAD`. The `guardring` of the pixel
 * geometry is the guardring of ONE sensor.
 */

/// @brief Width in pixels of one of the two sensors in the 2026 quad layout.
inline constexpr int Quad25_iLGAD_2026_sensor_width = 256;

/// @brief Pixel geometry of the 2026 quad layout. The pixel grid is the whole
/// 512x512 quad, the guardring (x = 8, y = 5) refers to each of the two
/// sensors individually.
inline constexpr defs::SensorPixelGeometry Quad25_iLGAD_2026_pix{
    512, 512, {8, 5}};

/// @brief Number of invalid strixel rows inserted between the bottom and the
/// top half of each sensor.
inline constexpr size_t Quad25_iLGAD_2026_strixel_gap_rows = 12;

/// @brief Number of invalid strixel columns inserted between the two sensors.
/// The 16 inactive pixel columns (2 x 8 guardring pixels) between the sensors
/// correspond to 16 / 3 = 5.33 strixel columns (a strixel is 3 pixels wide).
/// 6 columns are used, which also leaves room for the physical gap.
inline constexpr size_t Quad25_iLGAD_2026_strixel_gap_cols = 6;

/// @brief Bottom half of the left sensor (multiplicity 3, forward ordering)
inline constexpr defs::GroupConfig Quad25_iLGAD_2026_left_bottomhalf{
    StrxP25, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad25_iLGAD_2026_pix.guardring.x, // 8
     Quad25_iLGAD_2026_sensor_width - Quad25_iLGAD_2026_pix.guardring.x -
         1,                                       // 247
     Quad25_iLGAD_2026_pix.guardring.y,           // 5
     (Quad25_iLGAD_2026_pix.num_pix_y / 2) - 2}}; // 254
/* Number of strixel columns: 80
 * Number of strixel rows: 750
 ********************************/

/// @brief Top half of the left sensor (multiplicity 3, forward ordering)
inline constexpr defs::GroupConfig Quad25_iLGAD_2026_left_tophalf{
    StrxP25, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad25_iLGAD_2026_pix.guardring.x, // 8
     Quad25_iLGAD_2026_sensor_width - Quad25_iLGAD_2026_pix.guardring.x -
         1,                                     // 247
     (Quad25_iLGAD_2026_pix.num_pix_y / 2) + 1, // 257
     Quad25_iLGAD_2026_pix.num_pix_y - Quad25_iLGAD_2026_pix.guardring.y -
         1}}; // 506
/* Number of strixel columns: 80
 * Number of strixel rows: 750
 ********************************/

/// @brief Bottom half of the right sensor (multiplicity 3, forward ordering)
inline constexpr defs::GroupConfig Quad25_iLGAD_2026_right_bottomhalf{
    StrxP25, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad25_iLGAD_2026_sensor_width + Quad25_iLGAD_2026_pix.guardring.x, // 264
     Quad25_iLGAD_2026_pix.num_pix_x - Quad25_iLGAD_2026_pix.guardring.x -
         1,                                       // 503
     Quad25_iLGAD_2026_pix.guardring.y,           // 5
     (Quad25_iLGAD_2026_pix.num_pix_y / 2) - 2}}; // 254
/* Number of strixel columns: 80
 * Number of strixel rows: 750
 ********************************/

/// @brief Top half of the right sensor (multiplicity 3, forward ordering)
inline constexpr defs::GroupConfig Quad25_iLGAD_2026_right_tophalf{
    StrxP25, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad25_iLGAD_2026_sensor_width + Quad25_iLGAD_2026_pix.guardring.x, // 264
     Quad25_iLGAD_2026_pix.num_pix_x - Quad25_iLGAD_2026_pix.guardring.x -
         1,                                     // 503
     (Quad25_iLGAD_2026_pix.num_pix_y / 2) + 1, // 257
     Quad25_iLGAD_2026_pix.num_pix_y - Quad25_iLGAD_2026_pix.guardring.y -
         1}}; // 506
/* Number of strixel columns: 80
 * Number of strixel rows: 750
 ********************************/

/// @brief Sensor configuration of the 2026 quad layout with all four strixel
/// groups. Group order: left bottom, left top, right bottom, right top.
inline constexpr defs::SensorConfig<4> Quad25_iLGAD_2026{
    Quad25_iLGAD_2026_pix, //.pixel =
    // .group_configs
    {Quad25_iLGAD_2026_left_bottomhalf, Quad25_iLGAD_2026_left_tophalf,
     Quad25_iLGAD_2026_right_bottomhalf, Quad25_iLGAD_2026_right_tophalf}};

/************************************
 * Quad, two 1x2 chip iLGAD sensors side by side, 18.75 um (2026 layout)
 ************************************/

/* Same sensor layout and group placement as `Quad25_iLGAD_2026`, but with
 * strixels of 18.75 um pitch (multiplicity 4, `StrxP18`): a strixel is 4 pixels
 * wide and 1/4 pixel high. Each group is 240 x 250 pixels, which gives
 * 60 strixel columns and 1000 strixel rows.
 * Group coordinates are given in the quad's coordinate system, see
 * `Quad25_iLGAD_2026`.
 */

/// @brief Width in pixels of one of the two sensors in the 18.75 um quad.
inline constexpr int Quad18_iLGAD_2026_sensor_width = 256;

/// @brief Pixel geometry of the 18.75 um quad. The pixel grid is the whole
/// 512x512 quad, the guardring (x = 8, y = 5) refers to each of the two
/// sensors individually.
inline constexpr defs::SensorPixelGeometry Quad18_iLGAD_2026_pix{
    512, 512, {8, 5}};

/// @brief Number of invalid strixel rows inserted between the bottom and the
/// top half of each sensor (16 x 18.75 um = 300 um, as 12 x 25 um for 25 um).
inline constexpr size_t Quad18_iLGAD_2026_strixel_gap_rows = 16;

/// @brief Number of invalid strixel columns inserted between the two sensors.
/// The 16 inactive pixel columns (2 x 8 guardring pixels) between the sensors
/// correspond to exactly 16 / 4 = 4 strixel columns (a strixel is 4 pixels
/// wide).
inline constexpr size_t Quad18_iLGAD_2026_strixel_gap_cols = 4;

/// @brief Bottom half of the left sensor (multiplicity 4, forward ordering)
inline constexpr defs::GroupConfig Quad18_iLGAD_2026_left_bottomhalf{
    StrxP18, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad18_iLGAD_2026_pix.guardring.x, // 8
     Quad18_iLGAD_2026_sensor_width - Quad18_iLGAD_2026_pix.guardring.x -
         1,                                       // 247
     Quad18_iLGAD_2026_pix.guardring.y,           // 5
     (Quad18_iLGAD_2026_pix.num_pix_y / 2) - 2}}; // 254
/* Number of strixel columns: 60
 * Number of strixel rows: 1000
 ********************************/

/// @brief Top half of the left sensor (multiplicity 4, forward ordering)
inline constexpr defs::GroupConfig Quad18_iLGAD_2026_left_tophalf{
    StrxP18, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad18_iLGAD_2026_pix.guardring.x, // 8
     Quad18_iLGAD_2026_sensor_width - Quad18_iLGAD_2026_pix.guardring.x -
         1,                                     // 247
     (Quad18_iLGAD_2026_pix.num_pix_y / 2) + 1, // 257
     Quad18_iLGAD_2026_pix.num_pix_y - Quad18_iLGAD_2026_pix.guardring.y -
         1}}; // 506
/* Number of strixel columns: 60
 * Number of strixel rows: 1000
 ********************************/

/// @brief Bottom half of the right sensor (multiplicity 4, forward ordering)
inline constexpr defs::GroupConfig Quad18_iLGAD_2026_right_bottomhalf{
    StrxP18, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad18_iLGAD_2026_sensor_width + Quad18_iLGAD_2026_pix.guardring.x, // 264
     Quad18_iLGAD_2026_pix.num_pix_x - Quad18_iLGAD_2026_pix.guardring.x -
         1,                                       // 503
     Quad18_iLGAD_2026_pix.guardring.y,           // 5
     (Quad18_iLGAD_2026_pix.num_pix_y / 2) - 2}}; // 254
/* Number of strixel columns: 60
 * Number of strixel rows: 1000
 ********************************/

/// @brief Top half of the right sensor (multiplicity 4, forward ordering)
inline constexpr defs::GroupConfig Quad18_iLGAD_2026_right_tophalf{
    StrxP18, //.strixel
    {defs::ModuloOrdering::Forward},
    // .placement_on_sensor
    {Quad18_iLGAD_2026_sensor_width + Quad18_iLGAD_2026_pix.guardring.x, // 264
     Quad18_iLGAD_2026_pix.num_pix_x - Quad18_iLGAD_2026_pix.guardring.x -
         1,                                     // 503
     (Quad18_iLGAD_2026_pix.num_pix_y / 2) + 1, // 257
     Quad18_iLGAD_2026_pix.num_pix_y - Quad18_iLGAD_2026_pix.guardring.y -
         1}}; // 506
/* Number of strixel columns: 60
 * Number of strixel rows: 1000
 ********************************/

/// @brief Sensor configuration of the 18.75 um quad with all four strixel
/// groups. Group order: left bottom, left top, right bottom, right top.
inline constexpr defs::SensorConfig<4> Quad18_iLGAD_2026{
    Quad18_iLGAD_2026_pix, //.pixel =
    // .group_configs
    {Quad18_iLGAD_2026_left_bottomhalf, Quad18_iLGAD_2026_left_tophalf,
     Quad18_iLGAD_2026_right_bottomhalf, Quad18_iLGAD_2026_right_tophalf}};
} // namespace aare::remap::config::jungfrau

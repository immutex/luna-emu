// The entries of `by_hash::UINT_BUFFER`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // The shadow and raster classifiers access packed tile flags through R32_UINT:
    // table view containing a scalar unsigned UAV at user-data index 4, table dword 480.
    (0x9991e29feaa26e3e, (4, 480)),
    (0x67353810417f6c19, (4, 480)),
    (0x4e9b58cc637d9272, (4, 480)),
]

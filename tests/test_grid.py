import pytest

from earthlapse.grid import Grid, make_grid, overview_level, resolution_for, utm_epsg
from earthlapse.place import Area, square_around


def test_utm_zone_of_known_places():
    assert utm_epsg(18.99, 73.07) == 32643  # Mumbai, zone 43 north
    assert utm_epsg(-33.87, 151.21) == 32756  # Sydney, zone 56 south
    assert utm_epsg(52.39, 13.79) == 32633  # Berlin, zone 33 north
    assert utm_epsg(0.0, 180.0) == 32660


def test_resolution_doubles_past_the_pixel_cap():
    assert resolution_for(8_000) == 10
    assert resolution_for(12_000) == 10
    assert resolution_for(12_010) == 20
    assert resolution_for(25_000) == 40


def test_grid_snaps_to_whole_pixels_and_covers_the_area():
    grid = make_grid(square_around(18.99, 73.07, 7000, "x"))
    assert grid.epsg == 32643 and grid.resolution == 10
    assert grid.left % 10 == 0 and grid.top % 10 == 0
    # a little over 700 px: the square is slightly turned relative to the UTM grid
    assert 700 <= grid.width <= 715 and 700 <= grid.height <= 715


def test_overview_level_picks_the_nearest_zoomed_out_copy():
    assert overview_level(10, 10) is None
    assert overview_level(10, 20) == 0
    assert overview_level(10, 40) == 1
    assert overview_level(20, 20) is None
    assert overview_level(20, 40) == 0


def test_a_coarser_grid_keeps_the_corner_and_drops_a_partial_pixel():
    grid = Grid(32643, 300000.0, 2100000.0, 10.0, 801, 800)
    water = grid.coarser(2)
    assert (water.left, water.top, water.resolution, water.width, water.height) == (300000.0, 2100000.0, 20.0, 400, 400)
    assert grid.coarser(1) is grid


def test_an_area_is_never_bigger_than_the_pictures_can_be_read_for():
    # They have copies at 20, 40, 80 and 160 m, and asking for one that isn't there fails.
    largest = make_grid(square_around(18.99, 73.07, 192_000, "x"))
    assert largest.resolution == 160 and overview_level(10, largest.resolution) == 3
    for area in (square_around(18.99, 73.07, 200_000, "x"), square_around(18.99, 73.07, 1e200, "x"), Area("World", -180, -90, 180, 90)):
        with pytest.raises(ValueError, match="192 km is the most"):
            make_grid(area)

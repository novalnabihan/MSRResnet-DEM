import math

def m_per_deg(lat_deg: float) -> tuple[float, float]:
    """Meter per derajat (bujur, lintang) pada lintang tertentu, elipsoid WGS84."""
    lat = math.radians(lat_deg)
    m_lat = 111_132.954 - 559.822 * math.cos(2 * lat) + 1.175 * math.cos(4 * lat)
    m_lon = 111_412.84 * math.cos(lat) - 93.5 * math.cos(3 * lat)
    return m_lon, m_lat
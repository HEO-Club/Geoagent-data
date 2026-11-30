import pytest

from tool.streetview_query._place_match import matched_place_label, select_place


def place(name=None, *, lat=35, lon=139, **fields):
    row = {"location": {"lat": lat, "lon": lon}, **fields}
    if name:
        row["name"] = name
    return row


@pytest.mark.parametrize(("query", "candidate"), [
    ("郑州市", place("郑州市", match_level="市")),
    ("郑州", place("郑州市", match_level="市")),
    ("人民广场，南京", place("人民广场", formatted_address="江苏省南京市玄武区人民路")),
    ("中央公园，上海", place("中央公园", formatted_address="中国上海市黄浦区人民大道")),
    ("中央公园，玄武区，南京市", place("中央公园", formatted_address="江苏省南京市玄武区中山路")),
    ("中央公园，广西", place("中央公园", formatted_address="广西壮族自治区南宁市人民路")),
    ("中央公园，中国", place("中央公园", formatted_address="中国上海市黄浦区人民大道")),
    ("Café de Flore, Paris", place("Cafe de Flore", formatted_address="172 Boulevard Saint-Germain, Paris, France")),
    ("Brandenburg Gate, Berlin", place("Brandenburger Tor", aliases=["Brandenburg Gate"],
                                      formatted_address="Pariser Platz, Berlin")),
    ("Secretariat Halt Colombo", place("Secretariat Halt", formatted_address="Colombo, Sri Lanka")),
    ("Krung Thep", place("กรุงเทพมหานคร", namedetails={"name:en": "Krung Thep"})),
    ("Seoul City Hall", place(displayName={"text": "Seoul City Hall"})),
    ("大阪城公園", place(display_name="大阪城公園, 大阪市")),
    ("中山路１２号", place("黄浦区", formatted_address="上海市黄浦区中山路12号", match_level="门牌号")),
    ("浙江省杭州市上城区", place("上城区", formatted_address="浙江省杭州市上城区", match_level="区县")),
    ("30 Museum Street", place(formatted_address="30, Museum Street, London, UK", match_level="house")),
])
def test_place_identified_by_its_name_alias_or_address(query, candidate):
    assert select_place(query, [candidate]) == (candidate, "matched")


@pytest.mark.parametrize(("query", "candidate"), [
    ("Secretariat Halt, Colombo", place("Colombo", match_level="city", formatted_address="Colombo, Sri Lanka")),
    ("郑州市火车站", place("郑州市", match_level="市", formatted_address="河南省郑州市火车站")),
    ("Riverside Station", place("Mountain Station", formatted_address="Station Road, Riverside")),
    ("Central Station, Perth", place("Central Station", formatted_address="Sydney, Australia")),
    ("Paris", place("Acme Café", formatted_address="Paris, France")),
    ("中山路12号", place("黄浦区", formatted_address="上海市黄浦区中山路112号", match_level="门牌号")),
    ("中山路12号", place("黄浦区", formatted_address="上海市黄浦区新中山路12号", match_level="门牌号")),
    ("人民广场，南京", place("人民广场", formatted_address="上海市黄浦区南京西路")),
    ("中央公园，上海", place("中央公园", formatted_address="天津市和平区上海道88号")),
    ("中央公园，南京", place("中央公园", formatted_address="江苏省南京东路")),
    ("中央公园，南京", place("中央公园", formatted_address="某市和平区南京镇")),
    ("中央公园，中国", place("中央公园", formatted_address="中国银行东京分行旁")),
    ("Baan", place("บ้าน")),  # do not infer an unreported transliteration
    ("ป้า", place("ปา")),    # a Thai tone mark changes the word
    ("Berlin", place()),
    ("Berlin", place("Berlin", lat=95)),
])
def test_insufficient_evidence_does_not_start_a_panorama_search(query, candidate):
    assert select_place(query, [candidate]) == (None, "insufficient_match")


def test_first_coarse_result_does_not_hide_the_actual_landmark():
    city = place("Colombo", match_level="city")
    station = place("Secretariat Halt", formatted_address="Colombo, Sri Lanka")
    assert select_place("Secretariat Halt, Colombo", [city, station]) == (station, "matched")


def test_distinct_matches_are_ambiguous_but_known_city_can_disambiguate():
    north = place("Old Station", formatted_address="Old Station, York", lat=54)
    south = place("Old Station", formatted_address="Old Station, London", lat=51.5)
    assert select_place("Old Station", [north, south]) == (None, "ambiguous_place")
    assert select_place("Old Station, London", [north, south]) == (south, "matched")


def test_nearby_alternate_pins_can_refer_to_one_site():
    first, second = place("Example Museum"), place("Example Museum", lat=35.0002)
    assert select_place("Example Museum", [first, second]) == (first, "matched")
    assert select_place("Example Museum", []) == (None, "no_result")


@pytest.mark.parametrize(("query", "candidate", "label"), [
    ("杭州东站", place("上城区", formatted_address="杭州东站", match_level="兴趣点"), "杭州东站"),
    ("杭州东站", place("上城区", formatted_address="浙江省杭州市上城区杭州东站", match_level="兴趣点"),
     "浙江省杭州市上城区杭州东站"),
    ("Local Library", place("ห้องสมุด", aliases=["Local Library"], matched_name="Local Library"), "Local Library"),
    ("Brandenburg Gate", place("Brandenburger Tor", namedetails={"name:en": "Brandenburg Gate"}), "Brandenburg Gate"),
    ("Example Museum", place(display_name="Example Museum, Midvale"), "Example Museum, Midvale"),
])
def test_label_uses_the_matched_name_or_provider_address(query, candidate, label):
    assert select_place(query, [candidate])[0] == candidate
    assert matched_place_label(query, candidate) == label


@pytest.mark.parametrize(("city", "address"), [
    ("Berlin", "Berlin Museum, Munich, Germany"),
    ("Berlin", "Berlin Avenue, Munich, Germany"),
    ("York", "Berlin Museum, New York, United States"),
])
def test_landmark_or_partial_locality_cannot_fulfil_the_city_qualifier(city, address):
    assert select_place(f"Berlin Museum, {city}", [place("Berlin Museum", formatted_address=address)]) == (
        None, "insufficient_match")


@pytest.mark.parametrize("component", ["Berlin", "Berlin 10110", "10110 Berlin"])
def test_city_qualifier_matches_the_location_component_with_optional_postcode(component):
    row = place("Berlin Museum", formatted_address=f"Berlin Museum, {component}, Germany")
    assert select_place("Berlin Museum, Berlin", [row]) == (row, "matched")

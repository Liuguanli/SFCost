package io.github.liuguanli.sfcost.advisor.json;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class JsonTest {
  @Test
  void roundTripsNestedValues() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("s", "quote \" backslash \\ tab \t newline \n unicode \u00e9 \u0001");
    m.put("i", 42L);
    m.put("big", Long.MAX_VALUE);
    m.put("d", 2.5);
    m.put("neg", -0.125);
    m.put("t", true);
    m.put("n", null);
    m.put("list", Arrays.asList(1L, "x", Arrays.asList(), new LinkedHashMap<>()));
    String text = Json.write(m);
    Object back = Json.parse(text);
    assertEquals(m, back);
    assertEquals(text, Json.write(Json.parse(Json.pretty(m))));
  }

  @Test
  void writesJsonValuesAndEnums() {
    Json.JsonValue v = () -> Arrays.asList("a", Thread.State.NEW);
    assertEquals("{\"v\":[\"a\",\"NEW\"]}", Json.write(java.util.Collections.singletonMap("v", v)));
  }

  @Test
  void rejectsMalformedInput() {
    assertThrows(IllegalArgumentException.class, () -> Json.parse("{\"a\":}"));
    assertThrows(IllegalArgumentException.class, () -> Json.parse("[1,2"));
    assertThrows(IllegalArgumentException.class, () -> Json.parse("{} x"));
    assertThrows(IllegalArgumentException.class, () -> Json.parseObject("[1]"));
    List<?> list = (List<?>) Json.parse(" [ 1e3 , -2 , 0.5 ] ");
    assertTrue(list.get(0) instanceof Number);
    assertEquals(1000.0, ((Number) list.get(0)).doubleValue());
  }
}

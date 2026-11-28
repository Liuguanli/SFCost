package io.github.liuguanli.sfcost.advisor.record;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.Test;

class DecisionRecordTest {
  @Test
  void prefixesKeysAndAddsTheFormatVersion() {
    Map<String, String> p = new LinkedHashMap<>();
    p.put("decision-id", "d-1");
    p.put("sfc.layout.method", "m");
    DecisionRecord r = new DecisionRecord(p);
    assertEquals("1", r.get("version"));
    assertEquals("d-1", r.get("decision-id"));
    assertEquals("d-1", r.properties().get("sfc.layout.decision-id"));
    assertEquals("m", r.withPrefix("snapshot-property.x.").get("snapshot-property.x.method"));
  }

  @Test
  void rejectsKeysThatCaseInsensitiveOptionMapsWouldRename() {
    assertThrows(
        IllegalArgumentException.class,
        () -> new DecisionRecord(Collections.singletonMap("decisionId", "d-1")));
  }
}

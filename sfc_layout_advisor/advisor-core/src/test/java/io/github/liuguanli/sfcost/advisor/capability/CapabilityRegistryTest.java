package io.github.liuguanli.sfcost.advisor.capability;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.emit.Emitters;
import io.github.liuguanli.sfcost.advisor.json.Json;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;

class CapabilityRegistryTest {
  private static final Set<String> NONE = Collections.emptySet();

  private static List<String> ids(Resolution r) {
    List<String> out = new ArrayList<>();
    for (Method m : r.supported) {
      out.add(m.id);
    }
    return out;
  }

  @Test
  void versionsCompareNumerically() {
    assertTrue(Version.parse("1.10.0").compareTo(Version.parse("1.9.2")) > 0);
    assertEquals(0, Version.parse("1.2").compareTo(Version.parse("1.2.0")));
    assertEquals(0, Version.parse("3.5.5-SNAPSHOT").compareTo(Version.parse("3.5.5")));
    VersionRange r = VersionRange.parse(">=0.12.1 <1.0");
    assertTrue(r.contains(Version.parse("0.12.1")));
    assertTrue(r.contains(Version.parse("0.15.0")));
    assertFalse(r.contains(Version.parse("1.0.0")));
    assertFalse(r.contains(Version.parse("0.12.0")));
    assertTrue(VersionRange.parse("*").contains(Version.parse("0.0.1")));
    assertTrue(VersionRange.parse("=1.2.1").contains(Version.parse("1.2.1")));
    assertFalse(VersionRange.parse("=1.2.1").contains(Version.parse("1.2.0")));
    VersionRange union = VersionRange.parse("=3.3.3 || >=4.4.1 <5");
    assertTrue(union.contains(Version.parse("3.3.3")));
    assertTrue(union.contains(Version.parse("4.4.1")));
    assertTrue(union.contains(Version.parse("4.9.0")));
    assertFalse(union.contains(Version.parse("4.0.0")));
    assertFalse(union.contains(Version.parse("5.0.0")));
    assertEquals("=3.3.3 || >=4.4.1 <5", union.toString());
    assertThrows(IllegalArgumentException.class, () -> VersionRange.parse("=3.3.3 ||"));
  }

  @Test
  void builtinMapIsWellFormed() {
    CapabilityRegistry registry = CapabilityRegistry.builtin();
    assertEquals(15, registry.methods().size());
    for (Method m : registry.methods()) {
      assertTrue(Emitters.knownEmitters().contains(m.emitter), m.id);
      assertNotNull(m.source, m.id);
      assertTrue(m.id.startsWith(m.system + "."), m.id);
      Method back = Method.fromJson((Map<?, ?>) Json.parse(Json.write(m)));
      assertEquals(Json.write(m), Json.write(back), m.id);
    }
  }

  @Test
  void resolvesBySystemVersionAndComponents() {
    CapabilityRegistry registry = CapabilityRegistry.builtin();
    Resolution hudi = registry.resolve("Hudi", "1.2.1", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(6, hudi.supported.size());
    for (Method m : hudi.supported) {
      assertTrue(hudi.verified(m), m.id);
    }
    Resolution hudi10 = registry.resolve("hudi", "1.0.2", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(ids(hudi), ids(hudi10));
    for (Method m : hudi10.supported) {
      assertFalse(hudi10.verified(m), m.id);
    }
    Resolution oldHudi = registry.resolve("hudi", "0.12.0", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(Collections.singletonList("hudi.bulk_insert.linear"), ids(oldHudi));
    assertTrue(oldHudi.excluded.get("hudi.bulk_insert.zorder").contains("outside"));

    Resolution spark35 =
        registry.resolve(
            "iceberg", "1.12.0", Collections.singletonMap("spark", "3.5.5"), null, NONE, NONE);
    assertFalse(ids(spark35).contains("iceberg.rewrite.hilbert"));
    assertEquals("needs spark >=4.1, have 3.5.5", spark35.excluded.get("iceberg.rewrite.hilbert"));
    Resolution noSpark = registry.resolve("iceberg", "1.12.0", Collections.emptyMap(), null, NONE, NONE);
    assertTrue(noSpark.excluded.get("iceberg.rewrite.hilbert").contains("version not given"));
    Resolution spark41 =
        registry.resolve(
            "iceberg", "1.12.0", Collections.singletonMap("SPARK", "4.1.0"), null, NONE, NONE);
    assertTrue(ids(spark41).contains("iceberg.rewrite.hilbert"));

    Resolution delta = registry.resolve("delta", "3.2.0", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(Collections.singletonList("delta.optimize.zorder"), ids(delta));
    // Files sorted by the curve key (sortWithinFiles) need Delta 4.0; 3.3.3 and 4.4.1 are verified.
    Resolution delta3 = registry.resolve("delta", "3.3.3", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(Arrays.asList("delta.optimize.zorder", "delta.liquid.hilbert"), ids(delta3));
    assertTrue(delta3.supported.stream().allMatch(delta3::verified));
    Resolution delta4 = registry.resolve("delta", "4.4.1", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(
        Arrays.asList(
            "delta.optimize.zorder",
            "delta.liquid.hilbert",
            "delta.optimize.zorder.sorted",
            "delta.liquid.hilbert.sorted"),
        ids(delta4));
    assertTrue(delta4.supported.stream().allMatch(delta4::verified));
    Resolution delta40 = registry.resolve("delta", "4.0.0", Collections.emptyMap(), null, NONE, NONE);
    assertEquals(4, delta40.supported.size());
    assertFalse(delta40.supported.stream().anyMatch(delta40::verified));
  }

  @Test
  void filtersByPhaseAllowAndDeny() {
    CapabilityRegistry registry = CapabilityRegistry.builtin();
    Resolution write =
        registry.resolve("iceberg", "1.12.0", Collections.emptyMap(), Phase.WRITE, NONE, NONE);
    for (Method m : write.supported) {
      assertEquals(Phase.WRITE, m.phase, m.id);
    }
    Resolution allow =
        registry.resolve(
            "iceberg",
            "1.12.0",
            Collections.emptyMap(),
            null,
            Collections.singleton("iceberg.rewrite.zorder"),
            NONE);
    assertEquals(Collections.singletonList("iceberg.rewrite.zorder"), ids(allow));
    Resolution deny =
        registry.resolve(
            "iceberg",
            "1.12.0",
            Collections.emptyMap(),
            null,
            NONE,
            Collections.singleton("iceberg.rewrite.zorder"));
    assertEquals("in selection.deny", deny.excluded.get("iceberg.rewrite.zorder"));
    Resolution excluded = deny.exclude("iceberg.rewrite.sort.linear", "test");
    assertFalse(ids(excluded).contains("iceberg.rewrite.sort.linear"));
    assertEquals("test", excluded.excluded.get("iceberg.rewrite.sort.linear"));
  }

  @Test
  void userMethodsExtendOrReplaceTheMap() {
    String json =
        "{\"methods\": [{\"id\": \"iceberg.rewrite.zorder\", \"system\": \"iceberg\","
            + " \"versions\": \">=0.14.0\", \"verified\": \">=1.11.0 <1.13\", \"phase\": \"MAINTENANCE\","
            + " \"layout\": \"ICEBERG_ZORDER\", \"scope\": \"GLOBAL\", \"emitter\": \"iceberg.rewrite\"},"
            + " {\"id\": \"paimon.zorder\", \"system\": \"paimon\", \"versions\": \"*\","
            + " \"phase\": \"MAINTENANCE\", \"layout\": \"ICEBERG_ZORDER\", \"scope\": \"GLOBAL\","
            + " \"emitter\": \"paimon.sort_compact\"}]}";
    CapabilityRegistry registry =
        CapabilityRegistry.builtin().with(CapabilityRegistry.parseMethods(Json.parse(json)));
    assertEquals(16, registry.methods().size());
    Resolution r =
        registry.resolve("iceberg", "1.11.0", Collections.emptyMap(), null, NONE, NONE);
    assertTrue(r.verified(registry.method("iceberg.rewrite.zorder")));
    assertEquals(
        1,
        registry.resolve("paimon", "1.0", Collections.emptyMap(), null, NONE, NONE).supported.size());
    assertThrows(
        IllegalArgumentException.class, () -> CapabilityRegistry.parseMethods(Json.parse("{}")));
  }
}

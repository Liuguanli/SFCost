package io.github.liuguanli.sfcost.advisor.record;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.Serializable;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * The decision as flat {@code sfc.layout.*} string properties, small enough to store with the
 * table (table properties, commit metadata, snapshot summary) so readers can see which layout was
 * chosen, for which workload, and with which guarantee.
 *
 * <p>Keys are lower case ({@code sfc.layout.decision-id}): Spark hands write options to Iceberg and
 * Hudi through case-insensitive maps that lower-case the keys, so a camel-case key would be stored
 * under a different name in the commit metadata than in the table properties.
 */
public final class DecisionRecord implements Serializable, Json.JsonValue {
  private static final long serialVersionUID = 1L;
  public static final String PREFIX = "sfc.layout.";
  public static final String FORMAT_VERSION = "1";

  private final Map<String, String> properties;

  public DecisionRecord(Map<String, String> properties) {
    Map<String, String> copy = new LinkedHashMap<>();
    copy.put(PREFIX + "version", FORMAT_VERSION);
    for (Map.Entry<String, String> e : properties.entrySet()) {
      String key = e.getKey().startsWith(PREFIX) ? e.getKey() : PREFIX + e.getKey();
      if (!key.equals(key.toLowerCase(Locale.ROOT))) {
        throw new IllegalArgumentException("Record keys must be lower case: " + key);
      }
      copy.put(key, e.getValue());
    }
    this.properties = Collections.unmodifiableMap(copy);
  }

  /** Properties with the {@code sfc.layout.} prefix. */
  public Map<String, String> properties() {
    return properties;
  }

  public String get(String key) {
    return properties.get(key.startsWith(PREFIX) ? key : PREFIX + key);
  }

  /** Properties with the prefix replaced by {@code prefix}. */
  public Map<String, String> withPrefix(String prefix) {
    Map<String, String> out = new LinkedHashMap<>();
    properties.forEach((k, v) -> out.put(prefix + k.substring(PREFIX.length()), v));
    return out;
  }

  @Override
  public Object toJson() {
    return properties;
  }

  @Override
  public String toString() {
    return Json.write(properties);
  }
}

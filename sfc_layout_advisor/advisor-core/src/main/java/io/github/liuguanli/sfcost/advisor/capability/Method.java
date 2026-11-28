package io.github.liuguanli.sfcost.advisor.capability;

import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.keys.LayoutKind;
import io.github.liuguanli.sfcost.advisor.writer.Scope;
import java.io.Serializable;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/** One way a system can produce a layout, as declared in the capability map. */
public final class Method implements Serializable, Json.JsonValue {
  private static final long serialVersionUID = 1L;

  public final String id;
  public final String system;
  /** Releases where the method exists. */
  public final VersionRange versions;
  /** Releases whose key encoding and configuration were checked; null if none. */
  public final VersionRange verified;
  /** Other components, e.g. {@code spark}, with their required versions. */
  public final Map<String, VersionRange> requires;
  public final Phase phase;
  public final LayoutKind layout;
  public final Scope scope;
  public final ColumnOrder order;
  public final String emitter;
  public final String description;
  public final String source;

  public Method(
      String id,
      String system,
      VersionRange versions,
      VersionRange verified,
      Map<String, VersionRange> requires,
      Phase phase,
      LayoutKind layout,
      Scope scope,
      ColumnOrder order,
      String emitter,
      String description,
      String source) {
    this.id = id;
    this.system = system.toLowerCase(Locale.ROOT);
    this.versions = versions;
    this.verified = verified;
    this.requires = Collections.unmodifiableMap(new LinkedHashMap<>(requires));
    this.phase = phase;
    this.layout = layout;
    this.scope = scope;
    this.order = order;
    this.emitter = emitter;
    this.description = description;
    this.source = source;
  }

  public static Method fromJson(Map<?, ?> m) {
    Map<String, VersionRange> requires = new LinkedHashMap<>();
    Object req = m.get("requires");
    if (req instanceof Map) {
      for (Map.Entry<?, ?> e : ((Map<?, ?>) req).entrySet()) {
        requires.put(
            e.getKey().toString().toLowerCase(Locale.ROOT),
            VersionRange.parse(e.getValue().toString()));
      }
    }
    Object verified = m.get("verified");
    return new Method(
        required(m, "id"),
        required(m, "system"),
        VersionRange.parse(m.containsKey("versions") ? m.get("versions").toString() : "*"),
        verified == null ? null : VersionRange.parse(verified.toString()),
        requires,
        Phase.valueOf(required(m, "phase").toUpperCase(Locale.ROOT)),
        LayoutKind.valueOf(required(m, "layout").toUpperCase(Locale.ROOT)),
        Scope.valueOf(required(m, "scope").toUpperCase(Locale.ROOT)),
        ColumnOrder.valueOf(
            (m.containsKey("order") ? m.get("order").toString() : "ANY").toUpperCase(Locale.ROOT)),
        required(m, "emitter"),
        m.containsKey("description") ? m.get("description").toString() : "",
        m.containsKey("source") ? m.get("source").toString() : "");
  }

  private static String required(Map<?, ?> m, String key) {
    Object v = m.get(key);
    if (v == null) {
      throw new IllegalArgumentException("Capability method needs '" + key + "': " + m);
    }
    return v.toString();
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("id", id);
    m.put("system", system);
    m.put("versions", versions.toString());
    if (verified != null) {
      m.put("verified", verified.toString());
    }
    if (!requires.isEmpty()) {
      Map<String, Object> r = new LinkedHashMap<>();
      requires.forEach((k, v) -> r.put(k, v.toString()));
      m.put("requires", r);
    }
    m.put("phase", phase.name());
    m.put("layout", layout.name());
    m.put("scope", scope.name());
    m.put("order", order.name());
    m.put("emitter", emitter);
    m.put("description", description);
    m.put("source", source);
    return m;
  }
}

package io.github.liuguanli.sfcost.advisor.capability;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** The methods available for one (system, version, components) and why the others were dropped. */
public final class Resolution implements Serializable, Json.JsonValue {
  private static final long serialVersionUID = 1L;

  public final String system;
  public final String version;
  public final Map<String, String> components;
  public final List<Method> supported;
  /** Method id to the reason it is not a candidate. */
  public final Map<String, String> excluded;

  Resolution(
      String system,
      String version,
      Map<String, String> components,
      List<Method> supported,
      Map<String, String> excluded) {
    this.system = system;
    this.version = version;
    this.components = Collections.unmodifiableMap(new LinkedHashMap<>(components));
    this.supported = Collections.unmodifiableList(new ArrayList<>(supported));
    this.excluded = Collections.unmodifiableMap(new LinkedHashMap<>(excluded));
  }

  /** A copy with {@code methodId} moved from the supported methods to the exclusions. */
  public Resolution exclude(String methodId, String reason) {
    List<Method> kept = new ArrayList<>();
    for (Method m : supported) {
      if (!m.id.equals(methodId)) {
        kept.add(m);
      }
    }
    Map<String, String> dropped = new LinkedHashMap<>(excluded);
    dropped.put(methodId, reason);
    return new Resolution(system, version, components, kept, dropped);
  }

  /** True when the method's key and configuration were checked for this release. */
  public boolean verified(Method method) {
    return method.verified != null && method.verified.contains(Version.parse(version));
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("system", system);
    m.put("version", version);
    m.put("components", components);
    List<Object> ids = new ArrayList<>();
    for (Method method : supported) {
      Map<String, Object> entry = new LinkedHashMap<>();
      entry.put("id", method.id);
      entry.put("verified", verified(method));
      ids.add(entry);
    }
    m.put("supported", ids);
    m.put("excluded", excluded);
    return m;
  }
}

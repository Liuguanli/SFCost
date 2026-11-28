package io.github.liuguanli.sfcost.advisor.capability;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Capability map: which layout methods each system offers in which releases. The built-in map is
 * the resource {@code capabilities.json}; callers can add or replace methods by id.
 */
public final class CapabilityRegistry {
  private static final String RESOURCE = "capabilities.json";

  private final Map<String, Method> methods;

  private CapabilityRegistry(Map<String, Method> methods) {
    this.methods = methods;
  }

  public static CapabilityRegistry builtin() {
    try (InputStream in = CapabilityRegistry.class.getResourceAsStream(RESOURCE)) {
      if (in == null) {
        throw new IllegalStateException("Missing resource " + RESOURCE);
      }
      byte[] bytes = in.readAllBytes();
      return fromJson(Json.parse(new String(bytes, StandardCharsets.UTF_8)));
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  /** Accepts {@code {"methods": [...]}} or a bare array of methods. */
  public static CapabilityRegistry fromJson(Object json) {
    return new CapabilityRegistry(new LinkedHashMap<>()).with(parseMethods(json));
  }

  public static List<Method> parseMethods(Object json) {
    Object list = json instanceof Map ? ((Map<?, ?>) json).get("methods") : json;
    if (!(list instanceof List)) {
      throw new IllegalArgumentException("Capabilities need a 'methods' array");
    }
    List<Method> out = new ArrayList<>();
    for (Object item : (List<?>) list) {
      if (!(item instanceof Map)) {
        throw new IllegalArgumentException("Capability method must be an object: " + item);
      }
      out.add(Method.fromJson((Map<?, ?>) item));
    }
    return out;
  }

  /** A registry with {@code extra} added; a method with an existing id replaces it. */
  public CapabilityRegistry with(Collection<Method> extra) {
    Map<String, Method> merged = new LinkedHashMap<>(methods);
    for (Method m : extra) {
      merged.put(m.id, m);
    }
    return new CapabilityRegistry(merged);
  }

  public List<Method> methods() {
    return Collections.unmodifiableList(new ArrayList<>(methods.values()));
  }

  public Method method(String id) {
    return methods.get(id);
  }

  /**
   * Methods of {@code system} available in {@code version} whose component requirements hold.
   *
   * @param components other component versions, e.g. {@code spark -> 3.5.5}; a requirement on a
   *     missing component excludes the method
   * @param phase null for both phases
   * @param allow if non-empty, only these method ids
   * @param deny method ids to drop
   */
  public Resolution resolve(
      String system,
      String version,
      Map<String, String> components,
      Phase phase,
      Collection<String> allow,
      Collection<String> deny) {
    String sys = system.toLowerCase(Locale.ROOT);
    Version v = Version.parse(version);
    Map<String, String> comps = new LinkedHashMap<>();
    components.forEach((k, val) -> comps.put(k.toLowerCase(Locale.ROOT), val));
    List<Method> supported = new ArrayList<>();
    Map<String, String> excluded = new LinkedHashMap<>();
    for (Method m : methods.values()) {
      if (!m.system.equals(sys)) {
        continue;
      }
      String reason = null;
      if (!m.versions.contains(v)) {
        reason = sys + " " + version + " is outside " + m.versions;
      }
      for (Map.Entry<String, VersionRange> req : m.requires.entrySet()) {
        if (reason != null) {
          break;
        }
        String have = comps.get(req.getKey());
        if (have == null) {
          reason = "needs " + req.getKey() + " " + req.getValue() + " (version not given)";
        } else if (!req.getValue().contains(Version.parse(have))) {
          reason = "needs " + req.getKey() + " " + req.getValue() + ", have " + have;
        }
      }
      if (reason == null && phase != null && m.phase != phase) {
        reason = "phase " + m.phase + " not requested";
      }
      if (reason == null && !allow.isEmpty() && !allow.contains(m.id)) {
        reason = "not in selection.allow";
      }
      if (reason == null && deny.contains(m.id)) {
        reason = "in selection.deny";
      }
      if (reason == null) {
        supported.add(m);
      } else {
        excluded.put(m.id, reason);
      }
    }
    return new Resolution(sys, version, comps, supported, excluded);
  }
}

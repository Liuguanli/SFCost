package io.github.liuguanli.sfcost.advisor.emit;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Engine configuration that realizes a chosen layout, without engine code changes: Spark session
 * settings, DataFrame write options, table properties and SQL statements, in the order to apply.
 */
public final class LayoutConfig implements Serializable, Json.JsonValue {
  private static final long serialVersionUID = 1L;

  public final String methodId;
  public final String system;
  /** WRITE (apply to the next write) or MAINTENANCE (run the statements), or AS_IS. */
  public final String phase;
  public final List<String> columns;
  /** Set on the Spark session before the write or statements; restore afterwards. */
  public final Map<String, String> sessionConf;
  /** DataFrame writer options for the WRITE phase. */
  public final Map<String, String> writeOptions;
  /** SQL statements to run in order. */
  public final List<String> statements;
  public final List<String> notes;

  public LayoutConfig(
      String methodId,
      String system,
      String phase,
      List<String> columns,
      Map<String, String> sessionConf,
      Map<String, String> writeOptions,
      List<String> statements,
      List<String> notes) {
    this.methodId = methodId;
    this.system = system;
    this.phase = phase;
    this.columns = Collections.unmodifiableList(new ArrayList<>(columns));
    this.sessionConf = Collections.unmodifiableMap(new LinkedHashMap<>(sessionConf));
    this.writeOptions = Collections.unmodifiableMap(new LinkedHashMap<>(writeOptions));
    this.statements = Collections.unmodifiableList(new ArrayList<>(statements));
    this.notes = Collections.unmodifiableList(new ArrayList<>(notes));
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("method", methodId);
    m.put("system", system);
    m.put("phase", phase);
    m.put("columns", columns);
    m.put("sessionConf", sessionConf);
    m.put("writeOptions", writeOptions);
    m.put("statements", statements);
    m.put("notes", notes);
    return m;
  }

  @Override
  public String toString() {
    return Json.pretty(toJson());
  }
}

package io.github.liuguanli.sfcost.advisor.query;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;
import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.Serializable;
import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Weighted query workload over two layout columns.
 *
 * <p>Text format, one query per line ({@code #} starts a comment):
 *
 * <pre>
 *   2.5 | u &gt;= 10 AND u &lt; 20 AND v BETWEEN 0 AND 99
 *   v = 7
 * </pre>
 *
 * <p>Only conjunctions of {@code >=, >, <=, <, =, BETWEEN} against numeric literals are supported.
 * Predicates on other columns, or with other operators, are kept as ignored text: they never
 * refute a unit, so the estimate stays an upper bound.
 */
public final class Workload implements Serializable {
  private static final long serialVersionUID = 1L;
  private static final BigDecimal LONG_MIN = BigDecimal.valueOf(Long.MIN_VALUE);
  private static final BigDecimal LONG_MAX = BigDecimal.valueOf(Long.MAX_VALUE);

  private final String[] columns;
  private final ColumnType[] types;
  private final List<Query> queries;

  public Workload(String[] columns, ColumnType[] types, List<Query> queries) {
    if (columns.length != 2 || types.length != 2) {
      throw new IllegalArgumentException("Exactly two layout columns are supported");
    }
    if (queries.isEmpty()) {
      throw new IllegalArgumentException("Workload has no queries");
    }
    this.columns = columns.clone();
    this.types = types.clone();
    this.queries = Collections.unmodifiableList(new ArrayList<>(queries));
  }

  public String column(int i) {
    return columns[i];
  }

  public ColumnType type(int i) {
    return types[i];
  }

  public List<Query> queries() {
    return queries;
  }

  public double totalWeight() {
    double total = 0;
    for (Query query : queries) {
      total += query.weight;
    }
    return total;
  }

  /** SHA-256 over the normalized workload; recorded with every decision. */
  public String sha256() {
    StringBuilder canonical = new StringBuilder();
    canonical.append(columns[0]).append(':').append(types[0]).append(',')
        .append(columns[1]).append(':').append(types[1]).append('\n');
    for (Query query : queries) {
      canonical.append(query.weight).append('|').append(query.text.trim()).append('\n');
    }
    try {
      MessageDigest digest = MessageDigest.getInstance("SHA-256");
      byte[] hash = digest.digest(canonical.toString().getBytes(StandardCharsets.UTF_8));
      StringBuilder hex = new StringBuilder();
      for (byte b : hash) {
        hex.append(String.format("%02x", b & 0xff));
      }
      return hex.toString();
    } catch (NoSuchAlgorithmException e) {
      throw new IllegalStateException(e);
    }
  }

  public static Workload parseText(String text, String[] columns, ColumnType[] types) {
    List<Query> queries = new ArrayList<>();
    for (String raw : text.split("\\r?\\n")) {
      String line = raw;
      int hash = line.indexOf('#');
      if (hash >= 0) {
        line = line.substring(0, hash);
      }
      line = line.trim();
      if (line.isEmpty()) {
        continue;
      }
      double weight = 1.0;
      int bar = line.indexOf('|');
      if (bar >= 0) {
        weight = Double.parseDouble(line.substring(0, bar).trim());
        line = line.substring(bar + 1).trim();
      }
      queries.add(parseQuery(weight, line, columns, types));
    }
    return new Workload(columns, types, queries);
  }

  /**
   * JSON form: {@code {"queries": [{"weight": 2, "where": "u >= 1 AND v < 3"}, "v = 4"]}}; a bare
   * string is a query with weight 1.
   */
  public static Workload fromJson(Object json, String[] columns, ColumnType[] types) {
    List<?> items;
    if (json instanceof Map) {
      Object list = ((Map<?, ?>) json).get("queries");
      if (!(list instanceof List)) {
        throw new IllegalArgumentException("Workload JSON needs a 'queries' array");
      }
      items = (List<?>) list;
    } else if (json instanceof List) {
      items = (List<?>) json;
    } else {
      throw new IllegalArgumentException("Workload JSON must be an object or an array");
    }
    List<Query> queries = new ArrayList<>();
    for (Object item : items) {
      if (item instanceof String) {
        queries.add(parseQuery(1.0, (String) item, columns, types));
      } else if (item instanceof Map) {
        Map<?, ?> map = (Map<?, ?>) item;
        Object where = map.get("where");
        Object weight = map.get("weight");
        if (!(where instanceof String)) {
          throw new IllegalArgumentException("Query object needs a 'where' string");
        }
        double w = weight == null ? 1.0 : ((Number) weight).doubleValue();
        queries.add(parseQuery(w, (String) where, columns, types));
      } else {
        throw new IllegalArgumentException("Unsupported query entry: " + item);
      }
    }
    return new Workload(columns, types, queries);
  }

  public Object toJson() {
    List<Object> list = new ArrayList<>();
    for (Query query : queries) {
      Map<String, Object> entry = new java.util.LinkedHashMap<>();
      entry.put("weight", query.weight);
      entry.put("where", query.text);
      if (!query.ignored.isEmpty()) {
        entry.put("ignored", query.ignored);
      }
      list.add(entry);
    }
    return Collections.singletonMap("queries", list);
  }

  @Override
  public String toString() {
    return Json.write(toJson());
  }

  static Query parseQuery(double weight, String text, String[] columns, ColumnType[] types) {
    List<String> tokens = tokenize(text);
    List<Conjunct> conjuncts = new ArrayList<>();
    List<String> ignored = new ArrayList<>();
    int i = 0;
    while (i < tokens.size()) {
      int end = predicateEnd(tokens, i);
      List<String> predicate = tokens.subList(i, end);
      if (!parsePredicate(predicate, columns, types, conjuncts)) {
        ignored.add(String.join(" ", predicate));
      }
      i = end;
      if (i < tokens.size()) {
        if (!tokens.get(i).equalsIgnoreCase("AND")) {
          throw new IllegalArgumentException(
              "Only conjunctions are supported; unexpected '" + tokens.get(i) + "' in: " + text);
        }
        i++;
        if (i == tokens.size()) {
          throw new IllegalArgumentException("Dangling AND in: " + text);
        }
      }
    }
    return new Query(weight, text.trim(), conjuncts, ignored);
  }

  private static int predicateEnd(List<String> tokens, int start) {
    int i = start;
    while (i < tokens.size()) {
      String token = tokens.get(i);
      if (token.equalsIgnoreCase("OR")) {
        throw new IllegalArgumentException("OR is not supported; split the query into weighted parts");
      }
      if (token.equalsIgnoreCase("BETWEEN")) {
        // BETWEEN a AND b: the AND belongs to the predicate.
        i += 4;
        continue;
      }
      if (token.equalsIgnoreCase("AND")) {
        return i;
      }
      i++;
    }
    return Math.min(i, tokens.size());
  }

  private static boolean parsePredicate(
      List<String> p, String[] columns, ColumnType[] types, List<Conjunct> out) {
    if (p.size() == 5 && p.get(1).equalsIgnoreCase("BETWEEN") && p.get(3).equalsIgnoreCase("AND")) {
      int column = columnIndex(p.get(0), columns);
      if (column < 0 || !isNumber(p.get(2)) || !isNumber(p.get(4))) {
        return false;
      }
      addConjuncts(out, column, types[column], ">=", p.get(2));
      addConjuncts(out, column, types[column], "<=", p.get(4));
      return true;
    }
    if (p.size() != 3) {
      return false;
    }
    String left = p.get(0);
    String op = p.get(1);
    String right = p.get(2);
    if (!isComparison(op)) {
      return false;
    }
    int column = columnIndex(left, columns);
    if (column >= 0 && isNumber(right)) {
      addConjuncts(out, column, types[column], op, right);
      return true;
    }
    column = columnIndex(right, columns);
    if (column >= 0 && isNumber(left)) {
      addConjuncts(out, column, types[column], mirror(op), left);
      return true;
    }
    return false;
  }

  private static void addConjuncts(
      List<Conjunct> out, int column, ColumnType type, String op, String literal) {
    if (type.isFloating()) {
      double value = Double.parseDouble(literal);
      if (Double.isNaN(value)) {
        return;
      }
      long ord = Ordinals.ofDouble(value);
      // Parquet writes -0.0/+0.0 as min/max for zero, so strict bounds at zero stay inclusive.
      long strictStep = ord == 0 ? 0 : 1;
      switch (op) {
        case ">=":
          out.add(new Conjunct(column, true, ord));
          break;
        case ">":
          out.add(new Conjunct(column, true, ord + strictStep));
          break;
        case "<=":
          out.add(new Conjunct(column, false, ord));
          break;
        case "<":
          out.add(new Conjunct(column, false, ord - strictStep));
          break;
        default:
          out.add(new Conjunct(column, true, ord));
          out.add(new Conjunct(column, false, ord));
      }
      return;
    }
    BigDecimal value = new BigDecimal(literal);
    BigInteger floor = value.setScale(0, RoundingMode.FLOOR).toBigIntegerExact();
    BigInteger ceil = value.setScale(0, RoundingMode.CEILING).toBigIntegerExact();
    switch (op) {
      case ">=":
        out.add(new Conjunct(column, true, clamp(ceil)));
        break;
      case ">":
        out.add(new Conjunct(column, true, clamp(floor.add(BigInteger.ONE))));
        break;
      case "<=":
        out.add(new Conjunct(column, false, clamp(floor)));
        break;
      case "<":
        out.add(new Conjunct(column, false, clamp(ceil.subtract(BigInteger.ONE))));
        break;
      default:
        out.add(new Conjunct(column, true, clamp(ceil)));
        out.add(new Conjunct(column, false, clamp(floor)));
    }
  }

  private static long clamp(BigInteger value) {
    BigDecimal d = new BigDecimal(value);
    if (d.compareTo(LONG_MIN) < 0) {
      return Long.MIN_VALUE;
    }
    if (d.compareTo(LONG_MAX) > 0) {
      return Long.MAX_VALUE;
    }
    return value.longValue();
  }

  private static String mirror(String op) {
    switch (op) {
      case ">=":
        return "<=";
      case ">":
        return "<";
      case "<=":
        return ">=";
      case "<":
        return ">";
      default:
        return op;
    }
  }

  private static boolean isComparison(String op) {
    return op.equals(">=") || op.equals(">") || op.equals("<=") || op.equals("<") || op.equals("=");
  }

  private static int columnIndex(String token, String[] columns) {
    String name = unquote(token);
    for (int i = 0; i < columns.length; i++) {
      if (columns[i].equalsIgnoreCase(name)) {
        return i;
      }
    }
    return -1;
  }

  private static String unquote(String token) {
    if (token.length() >= 2) {
      char first = token.charAt(0);
      char last = token.charAt(token.length() - 1);
      if ((first == '`' && last == '`') || (first == '"' && last == '"')) {
        return token.substring(1, token.length() - 1);
      }
    }
    return token;
  }

  private static boolean isNumber(String token) {
    try {
      new BigDecimal(token);
      return true;
    } catch (NumberFormatException e) {
      return false;
    }
  }

  private static List<String> tokenize(String text) {
    List<String> tokens = new ArrayList<>();
    int i = 0;
    while (i < text.length()) {
      char c = text.charAt(i);
      if (Character.isWhitespace(c)) {
        i++;
      } else if (c == '>' || c == '<' || c == '=' || c == '!') {
        int j = i + 1;
        if (j < text.length() && (text.charAt(j) == '=' || (c == '<' && text.charAt(j) == '>'))) {
          j++;
        }
        String op = text.substring(i, j);
        tokens.add(op.equals("==") ? "=" : op);
        i = j;
      } else if (c == '`' || c == '"') {
        int j = text.indexOf(c, i + 1);
        if (j < 0) {
          throw new IllegalArgumentException("Unterminated quoted identifier in: " + text);
        }
        tokens.add(text.substring(i, j + 1));
        i = j + 1;
      } else if (c == '(' || c == ')') {
        throw new IllegalArgumentException("Parentheses are not supported in: " + text);
      } else {
        int j = i;
        while (j < text.length()) {
          char d = text.charAt(j);
          if (Character.isWhitespace(d) || d == '>' || d == '<' || d == '=' || d == '!'
              || d == '(' || d == ')') {
            break;
          }
          j++;
        }
        tokens.add(text.substring(i, j));
        i = j;
      }
    }
    for (int k = 0; k < tokens.size(); k++) {
      String upper = tokens.get(k).toUpperCase(Locale.ROOT);
      if (upper.equals("AND") || upper.equals("OR") || upper.equals("BETWEEN")) {
        tokens.set(k, upper);
      }
    }
    return tokens;
  }
}

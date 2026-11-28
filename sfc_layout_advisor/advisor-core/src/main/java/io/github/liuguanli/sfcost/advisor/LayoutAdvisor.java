package io.github.liuguanli.sfcost.advisor;

import io.github.liuguanli.sfcost.advisor.capability.CapabilityRegistry;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import java.nio.file.Paths;
import java.time.Clock;
import java.util.List;

/** Entry point of the layout advisor. */
public final class LayoutAdvisor {
  private LayoutAdvisor() {}

  /**
   * Opens a session with the built-in capability map. If {@code log} is null, the session creates
   * its own log (appending to {@code request.logFile} when set) and closes it with the session.
   */
  public static AdviceSession open(AdvisorRequest request, OperationLog log) {
    return open(request, CapabilityRegistry.builtin(), log, Clock.systemUTC());
  }

  public static AdviceSession open(
      AdvisorRequest request, CapabilityRegistry registry, OperationLog log, Clock clock) {
    if (log != null) {
      return new AdviceSession(request, registry, log, false, clock);
    }
    OperationLog own =
        request.logFile == null
            ? OperationLog.inMemory()
            : OperationLog.toFile(Paths.get(request.logFile));
    return new AdviceSession(request, registry, own, true, clock);
  }

  /** Opens a session, runs both passes over in-memory input tasks and closes the session. */
  public static Decision adviseLocal(AdvisorRequest request, List<Rows> tasks, OperationLog log) {
    try (AdviceSession session = open(request, log)) {
      return session.adviseLocal(tasks);
    }
  }
}

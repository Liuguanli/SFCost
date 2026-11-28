package io.github.liuguanli.sfcost.advisor.spark;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.io.ObjectStreamClass;
import java.io.Serializable;
import java.io.UncheckedIOException;

/**
 * Java serialization of advisor objects. Spark ships task results and broadcasts with {@code
 * spark.serializer}, often Kryo (Hudi requires it), whose default serializer skips Java
 * serialization semantics and cannot rebuild unmodifiable collections; byte arrays work under any
 * serializer setting, including {@code spark.kryo.registrationRequired}.
 */
final class JavaBytes {
  /** Identity of the byte-array merges: no summary yet. */
  static final byte[] EMPTY = new byte[0];

  private JavaBytes() {}

  static byte[] write(Serializable value) {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
      out.writeObject(value);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    return bytes.toByteArray();
  }

  static <T> T read(byte[] data, Class<T> type) {
    try (ObjectInputStream in = new AdvisorObjectInputStream(new ByteArrayInputStream(data))) {
      return type.cast(in.readObject());
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    } catch (ClassNotFoundException e) {
      throw new IllegalStateException(e);
    }
  }

  /** Resolves classes with the loader of the advisor classes before the default lookup. */
  private static final class AdvisorObjectInputStream extends ObjectInputStream {
    AdvisorObjectInputStream(InputStream in) throws IOException {
      super(in);
    }

    @Override
    protected Class<?> resolveClass(ObjectStreamClass desc)
        throws IOException, ClassNotFoundException {
      try {
        return Class.forName(desc.getName(), false, JavaBytes.class.getClassLoader());
      } catch (ClassNotFoundException e) {
        return super.resolveClass(desc);
      }
    }
  }
}

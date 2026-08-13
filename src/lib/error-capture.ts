type CapturedError = Error | unknown;

let lastCapturedError: CapturedError | null = null;

export function captureError(error: CapturedError): void {
  lastCapturedError = error instanceof Error ? error : new Error(String(error));
}

export function consumeLastCapturedError(): CapturedError | null {
  const error = lastCapturedError;
  lastCapturedError = null;
  return error;
}

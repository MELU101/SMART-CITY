export function renderErrorPage(): string {
  return `<!DOCTYPE html>
  <html lang="en">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>Smart City Error</title>
      <style>
        :root { color-scheme: dark; }
        body {
          margin: 0;
          font-family: Arial, sans-serif;
          background: #07111d;
          color: #f8fafc;
          display: grid;
          place-items: center;
          min-height: 100vh;
          padding: 24px;
        }
        .card {
          max-width: 560px;
          padding: 24px;
          border-radius: 16px;
          background: #0f172a;
          border: 1px solid #1e293b;
          box-shadow: 0 16px 40px rgba(0, 0, 0, 0.25);
        }
        h1 { margin-top: 0; font-size: 1.4rem; }
        p { line-height: 1.6; color: #cbd5e1; }
      </style>
    </head>
    <body>
      <div class="card">
        <h1>Something went wrong</h1>
        <p>The Smart City dashboard could not load properly. Please refresh the page or check the browser console for details.</p>
      </div>
    </body>
  </html>`;
}

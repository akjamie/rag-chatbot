# Keycloak Local OIDC Setup (Google + GitHub Identity Broker)

## 1. Start Keycloak

```powershell
cd d:\workbench\sandbox\rag-chatbot\rag-chatbot
docker compose --profile oidc up -d keycloak
```

- Admin Console: `http://127.0.0.1:8080/admin` (`admin` / `admin`, override with `KEYCLOAK_ADMIN` / `KEYCLOAK_ADMIN_PASSWORD`)
- Realm Issuer: `http://127.0.0.1:8080/realms/rag-portal`
- No default/anonymous app users are seeded (`users: []`). Unauthenticated requests are rejected with `401` in `AUTH_MODE=oidc`. Sign in via Google or GitHub after configuring their Client ID & Secret below.

## 2. Enable Google Login (OIDC)

1. In Google Cloud Console -> APIs & Services -> Credentials -> Create OAuth 2.0 Client ID (Web application).
2. Add **Authorized redirect URI**:
   `http://127.0.0.1:8080/realms/rag-portal/broker/google/endpoint`
3. In Keycloak Admin (`rag-portal` realm) -> **Identity providers** -> **Google**:
   - Paste `Client ID` and `Client Secret`
   - Toggle **Enabled = ON** and Save.

## 3. Enable GitHub Login (OAuth 2.0 bridged to OIDC by Keycloak)

1. In GitHub -> Settings -> Developer settings -> OAuth Apps -> New OAuth App.
2. Set **Authorization callback URL**:
   `http://127.0.0.1:8080/realms/rag-portal/broker/github/endpoint`
3. In Keycloak Admin (`rag-portal` realm) -> **Identity providers** -> **GitHub**:
   - Paste `Client ID` and `Client Secret`
   - Toggle **Enabled = ON** and Save.

## 4. Grant Admin Role (Least Privilege)

New Google / GitHub users automatically get **`member`** (read-only KB + chat).
To grant document upload/delete/metadata privileges, add the user to group **`rag-admins`** in Keycloak Admin -> **Users** -> **Groups**.

## 5. Enable OIDC on Backends (`.env`)

```env
AUTH_MODE=oidc
OIDC_ISSUER=http://127.0.0.1:8080/realms/rag-portal
OIDC_CLIENT_ID=rag-chatbot-ui
OIDC_AUDIENCE=rag-chatbot-ui,rag-kb-ui
OIDC_ADMIN_GROUPS=admin,rag-admins
```

## 6. Proxy & Persistence Notes (`docker-compose.yml`)

- **Data persistence**: `/opt/keycloak/data/h2` is mounted to named volume `keycloak_data` so realms, users, and Google/GitHub secrets survive container restarts.
- **Outbound HTTP proxy (non-TUN environments)**: Keycloak 26's `SimpleHttp` client does not read JVM `-Dhttps.proxyHost` properties. `docker-compose.yml` configures `KC_SPI_CONNECTIONS_HTTP_CLIENT_DEFAULT_PROXY_MAPPINGS=.+;http://host.docker.internal:7890` (override with `KEYCLOAK_PROXY_MAPPINGS`).
- **GitHub IdP troubleshooting**:
  - `403 Resource not accessible by integration` on `/user/emails`: use a classic **GitHub OAuth App**, or grant **Account permissions → Email addresses: Read-only** on a GitHub App.
  - `SSLHandshakeException` on callback: verify your proxy node can reach `github.com:443`.
- **Realm brand**: `displayName` is set to `AI Workspace`.

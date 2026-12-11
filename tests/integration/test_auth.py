def _register(client, email="a@index.io", org="Acme"):
    return client.post("/api/v1/auth/register", json={
        "email": email, "password": "supersecret", "full_name": "A", "organization_name": org,
    })


def test_register_creates_tenant_and_me_works(client):
    r = _register(client)
    assert r.status_code == 201, r.text
    data = r.json()["data"]
    access = data["access_token"]
    assert data["user"]["email"] == "a@index.io"

    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access}"})
    assert me.status_code == 200
    assert me.json()["data"]["email"] == "a@index.io"

    orgs = client.get("/api/v1/organizations", headers={"Authorization": f"Bearer {access}"}).json()["data"]
    assert len(orgs) == 1
    ws = client.get(f"/api/v1/organizations/{orgs[0]['id']}/workspaces",
                    headers={"Authorization": f"Bearer {access}"}).json()["data"]
    assert [w["slug"] for w in ws] == ["default"]


def test_duplicate_email_conflicts(client):
    assert _register(client).status_code == 201
    r = _register(client)
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "conflict"


def test_login_wrong_password_rejected(client):
    _register(client)
    r = client.post("/api/v1/auth/login", json={"email": "a@index.io", "password": "WRONG"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_me_requires_access_token(client):
    assert client.get("/api/v1/auth/me").status_code == 401
    # a refresh token must not authenticate /me
    refresh = _register(client).json()["data"]["refresh_token"]
    r = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {refresh}"})
    assert r.status_code == 401


def test_refresh_rotates_and_old_token_revoked(client):
    refresh = _register(client).json()["data"]["refresh_token"]
    r = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh})
    assert r.status_code == 200
    new = r.json()["data"]
    # reusing the rotated-out token must fail
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": refresh}).status_code == 401
    # new access token works
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {new['access_token']}"}).status_code == 200


def test_logout_revokes_refresh(client):
    refresh = _register(client).json()["data"]["refresh_token"]
    assert client.post("/api/v1/auth/logout", json={"refresh_token": refresh}).status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": refresh}).status_code == 401


def test_web_ui_is_served_at_root(client):
    r = client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "/api/v1" in r.text and "<title>Index · Platform</title>" in r.text


def test_registration_can_be_closed(client, monkeypatch):
    from app.core.config import get_settings
    monkeypatch.setattr(get_settings(), "registration_open", False)
    r = client.post("/api/v1/auth/register", json={"email": "x@index.io", "password": "supersecret",
                                                   "organization_name": "X"})
    assert r.status_code == 403 and "closed" in r.json()["error"]["message"]

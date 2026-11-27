# Inkling Remote VPS deployment

This bundle is staged for **{{PHONE_HOST}}** on **{{TUNNEL_HOST}}**. Preparation runs entirely on the laptop. The phone sign-in code and private SSH key stay there.

When deployment is authorized, use the existing VPS web server and add a dedicated virtual host for the phone hostname. The model and chat history live on the laptop. The VPS terminates HTTPS and can see chat traffic, so keep access to that machine restricted.

1. Create the dedicated Linux account `inkling-tunnel` with a home directory and disabled password. Install this bundle’s `authorized_keys` as that user’s `~/.ssh/authorized_keys`, owned by the account, with mode 0700 on the directory and 0600 on the file.
2. Apply `sshd-inkling.conf` to that account in the existing OpenSSH configuration. Confirm the effective settings using `sshd -T -C user=inkling-tunnel,host=localhost,addr=127.0.0.1`, validate with `sshd -t`, then reload the service. The account can only request the designated loopback TCP listener and cannot open a shell.
3. Point the phone hostname at the VPS after DNS changes are approved. With Caddy, import the provided site fragment, validate and reload the existing configuration. With Nginx, provision a valid certificate for this hostname using the site's existing certificate workflow, include the location fragment in its HTTPS server block, redirect HTTP to HTTPS, test with `nginx -t` and reload. Only the web server needs to reach port 18300.
4. Verify the VPS host key independently and pin it in the Windows user’s OpenSSH known_hosts for **{{TUNNEL_HOST}}**. On the laptop, stop any local preview process, then run `Start Inkling Remote.cmd --connect`. Add `--enable-startup` to reconnect after Windows sign-in. The laptop recreates interrupted SSH connections automatically.
5. On the laptop, open `http://127.0.0.1:8299/` and reveal the phone sign-in code. On Android, open **https://{{PHONE_HOST}}** in Chrome, sign in, then choose **Add to Home screen → Install**. Turn off Wi-Fi and send a message to verify cellular access.

To disconnect, stop the laptop's `inkling-remote.exe` and its dedicated tunnel. Use `Start Inkling Remote.cmd --disable-startup` if automatic startup was enabled. Removing this account's authorized key revokes future connections.

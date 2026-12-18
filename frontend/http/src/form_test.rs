use crate::form::multipart_parts;

#[test]
fn boundary_lines() {
    let (prompt, image) = (
        b"Print --B on a poster\r\n--Blue\n--B--more",
        b"\xff--B--\x00\r\n",
    );
    let mut body = b"--B\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\n".to_vec();
    body.extend([&prompt[..], b"\r\n--B\r\nContent-Disposition: form-data; "].concat());
    body.extend(
        [
            &b"filename=\"x.png\"; name=\"image\"\r\n\r\n"[..],
            image,
            b"\r\n--B--\r\n",
        ]
        .concat(),
    );
    let ct = "multipart/form-data; boundary=B";
    let fields = multipart_parts(ct, &body).unwrap();
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].data, prompt);
    assert_eq!(fields[1].data, image);
    assert!(multipart_parts(ct, &body[..body.len() - 7]).is_err());
    let lf = b"--B\nContent-Disposition: form-data; name=image\n\nA\r\n\r\nB\n--B--";
    assert_eq!(multipart_parts(ct, lf).unwrap()[0].data, b"A\r\n\r\nB");
}

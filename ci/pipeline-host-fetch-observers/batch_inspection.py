"""Inert bounded batch inspection. No source filesystem, writer or live route."""
import archive_inspection as obs
import admission_glue as a
import materialization as m
import package_admission as pkg

ACTUAL_BATCH_SEAL=None
BATCH_OCTAL_HOLD=None
BATCH_NATIVE_HOLD=None
BATCH_TEXT_HOLD=None
BATCH_PREFIX_HOLD=None
ACTUAL_OBSERVER_SEAL=None
FETCH_SHA="d5f08a8265b779c4f9eb8592747d6c300c9cf70e3ab1e4b77fde234c4af8f994"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def h(v):return pkg.h(v)
def digest(v):return a.digest(v)

def scope_plan(scope_raw,fetch_raw=None,*,fictional=False):
    """Pure exact location and archive identity bridge; not a transport receipt."""
    need(type(fictional)is bool,"FIXTURE")
    if fictional:
        need(fetch_raw is None,"FIXTURE_FETCH")
        entries=a.fixture_scope(scope_raw)
        paths=tuple(sorted(entries))
        targets={}
        for p in paths:
            e=entries[p];k=(e["name"],e["version"])
            pair=(e["resolved"],e["integrity"])
            need(k not in targets or targets[k]==pair,"DUPLICATE_COORDINATE")
            targets[k]=pair
        return tuple((i,*k,*targets[k]) for i,k in enumerate(sorted(targets))),tuple((p,entries[p]["name"],entries[p]["version"]) for p in paths)
    need(type(scope_raw)is bytes and len(scope_raw)==pkg.SCOPE_BYTES and pkg.sha(scope_raw)==pkg.SCOPE_SHA,"SCOPE_PIN")
    need(type(fetch_raw)is bytes and len(fetch_raw)==53810 and pkg.sha(fetch_raw)==FETCH_SHA,"FETCH_PIN")
    q=pkg.strict_json(scope_raw,262144);f=pkg.strict_json(fetch_raw,65536)
    need(q["actual_authority"] is False and f["authority"] is False and f["count"]==223 and f["per_cap"]==m.Limits().compressed,"SCOPE")
    targets=tuple((r["ordinal"],r["name"],r["version"],r["url"],r["integrity"]) for r in f["targets"])
    coords={(n,v):(u,s) for _,n,v,u,s in targets}
    selected={(r["name"],r["version"]):(r["resolved"],r["integrity"]) for r in q["identities"]}
    paths=tuple((r["path"],r["name"],r["version"]) for r in q["locations"])
    need(len(targets)==len(coords)==len(selected)==223 and selected==coords and tuple(r[0] for r in targets)==tuple(range(223)),"COORDINATES")
    need(len(paths)==len({p for p,_,_ in paths})==225 and {(n,v) for _,n,v in paths}==set(coords),"LOCATIONS")
    return targets,paths

# Exact retained R031 provider result. Public ordinal/digest/class/hold only.
FACTS_PRIOR_TERMINAL="c8ace45edd6e392465ed7a5846d8aebb3fd28fc8462466ee03bce0ba48037b9a"
FACTS_PRIOR_BATCH="5c4f388f882d0c07c04b122d2286603595ec023138c27d29b6788292da195a7f"
FACTS_PRIOR_RUN=53227590171
FACTS_PRIOR_JOB=164832798198
FACTS_CAP=72*1024
FACTS_CLASSES=('ARCHIVE_OR_COMPRESSED_REVIEW_HOLD', 'DATA_OR_NODE_SOURCE_NO_NATIVE_SIGNATURE', 'DIRECT_SCRIPT_OR_EXEC_MODE_REVIEW_HOLD', 'EXACT_EMPTY_FIXTURE_OMITTED_REVIEW_HOLD', 'EXPECTED_NATIVE', 'PACKAGE_DECLARATION_REVIEW_HOLD', 'UNEXPECTED_NATIVE_OR_LOADABLE_HOLD')
FACTS_HOLDS=('ACCEPT_DEPENDENCIES_REVIEW', 'BIN_DRIFT', 'BIN_UNPROJECTED_REVIEW', 'DECLARATION_DRIFT', 'EXACT_SOURCE_EXCEPTION_REVIEW', 'INSTALL_BEHAVIOR_REVIEW', 'OPTIONAL_OVERRIDE_REVIEW', 'SCRIPT_DIGEST_DRIFT', 'SCRIPT_PRESENCE_DRIFT', 'UNEXPECTED_PAYLOAD', 'UNPROJECTED_METADATA')
FACTS_ROWS=((0, '80ad358ef6949623dcd4c1d611a829cf447bc54d3aaff4af72d4199770c2898e', '2156259898a56050baade8a539cbe80652a25054b7f3b89d1fc3192b90889a51', (0, 4, 0, 0, 0, 1, 0), 0), (2, 'e1b8a04294c114cdd66d811e45ed061a10a5d0ff275339b228b8e5f85e4e9235', '6d4bc59cefe4706be509fef749ce3ed4e5d4641c4d3ea0e90e79f4884214f3aa', (0, 14, 0, 0, 0, 1, 0), 0), (6, 'f09e1f5bd1d56ca76d5394aa308110f02427b793fd3aebf5a66a01c2626a567b', 'b11e78819544a6606e3317647a5593c102ea38d3c5afae62cd63f9c2c369485a', (0, 3, 0, 0, 0, 1, 0), 0), (15, '53bf129d79efdb75555f2339506e3b717db24c7bf098b6ce5ea1a77511841d2e', 'e9a8c4d2c17678b0e9b471601ac0ad37cbbed863d39fb804506823a2f2856971', (0, 6, 1, 0, 0, 1, 0), 4), (22, 'ecc929a4468fb7658e433c5be5be711485888467cee1f5cb97934880627e8f0f', '9573bb2233aab0f9ea7647d5cca9726113cc1768de61d66b17267f4db84488f6', (0, 1, 0, 0, 1, 1, 0), 0), (23, 'e1a9cd5899a38a14d9ba8ac18fd3192a6450feb382d44fe09ede2ec3d192a199', 'bc5282c79f68d01e1516385aee4ffbe6ba955f023e685f3cf2fd3ffcb00c8841', (0, 78, 0, 0, 0, 1, 0), 0), (24, '4894ab5d406d5e1291b3173a64ee4a80f962b7e1b0e05b0e7c4cbc8c3f7aa380', 'bc16f658c1f6d63e0c8738ab881d03f49f1955d8f853cdcb8f7d315cf62f0082', (0, 30, 0, 0, 0, 1, 0), 0), (25, '884bc560f2b8a608a68e4eb384fa4d22136c8e6c7a7a65fb964d60824dcf71b4', '70b16782a39ad16672e47c33473559a25bff9640214df91cb9dd153005d71a02', (0, 31, 0, 0, 0, 1, 0), 0), (26, '9a342285e598782cc935fbfb0e82ae5ae364e152afad244d0b12e9e16235bce4', '09e2fd7a6d33bac00b0f2d8a40701c941fcc25c968be108568650f6a06b8fb22', (0, 7, 0, 0, 0, 1, 0), 0), (27, '89d65453c7bc13b196ec3d7f03762a209be1be0259951c968c69ffdc92b677dd', 'f30a35f6af8c347d01b8ff2f8662272f7d986cf21b916704d86c249a90b97e25', (0, 31, 0, 0, 0, 1, 0), 0), (28, '75e8ad2b3724faa8b7043ab7ad6e1c7fbeaa306473f97e44cd34511b34f339bb', 'c64c71a119630d5abe8246889edf334b2ca9ddad094e20d623332956b1453ccf', (0, 51, 0, 0, 0, 1, 0), 0), (29, '47f56b1326ccd086680553cea77c7e918ff096c1b73387db7ae1e4bfec1430eb', 'a924bfa317c78e8bdbb0bd361522aba431fffe0878bf3699a8cb35a6e50cf94c', (0, 22, 0, 0, 0, 1, 0), 8), (30, '506fb32dceb4670613bca572d2aa5fee26c75eb463b760d356ec7eb848ea1a1c', 'd8f8533551f21aca87b3fc2d4bc2e2cc7ab221104902c07da3df20baaf52136b', (0, 14, 0, 0, 0, 1, 0), 8), (31, '64aac96285c15c6a2511179e81e091c30eb8303d85e3867e5ccb7d9aae5266cb', 'cbf9621f69b822ce97f71e842fea8e7bf9c7e986f01285689ede282092727d3d', (0, 24, 0, 0, 0, 1, 0), 8), (32, 'c8a81388771bec69a53559c4134bf0baacc319c54b5a909676fcd40990180f26', '9ec82a8e4971899006c14628083dbfd6e00dd5e6b4776a3df2e5a8ef1eab1507', (0, 5, 0, 0, 0, 1, 0), 0), (33, '1bc4f58d28ab0368705aa9cab73d6d79a4da48a8f0629eacba13392d4933bf05', '2a6add04a93cbe59f6af6d687fee455babbc113c780579d3e64573196b36967c', (0, 1, 0, 0, 1, 1, 0), 0), (34, '379dd20575205f8f9ee5c5b0caeaa7076166f921d4cbb52ca77544e900f9c592', 'a7cb7268be280ab518d450f8c3b07c86f23417225c0ab53691ed59b3067cceaf', (0, 6, 0, 0, 0, 1, 0), 0), (36, 'bf325c82d16cea6fc7dc78de89d23041e5af0ad70f042eb7c14ffb670048b508', 'c4913a1316e41bf4a71b422e9aaa1095345cce29ec47b8cac270ecb986df4dce', (0, 4, 0, 0, 0, 0, 0), 1024), (38, '46cceb9b99a384bc3ef578f4ebf00c4c39d5d641ceccf2ea0dd669225c2207c4', '2cc7973029fb3b69f77cf55b42be307ff34f63a68e55a173872a9712253fbc90', (0, 4, 0, 0, 0, 0, 0), 1024), (39, '316c393f93ee16e1556e777031c48b5639723d5201e7085694ca5adaa40a2aaf', '5f0c52e34238e17d2d9a2d6e9b85530765afae645f265e0e14263ebeecdd7f94', (0, 5, 0, 0, 0, 0, 0), 1024), (40, '6786caf13f1e202ff587188375c45f47396c925ccefb4c9ea00c7298c42c5e5f', 'a08744f78ca2ffc4ce3fbdbedb17db9fac85dd1d3d67e33800e2e2d0859da0a0', (0, 4, 0, 0, 0, 0, 0), 1024), (41, '4462bfd04b1f1687b0d92ddd4d7d77df7535d1c2ca6cfd596a8cbc4a8837a275', 'ca73ea290f4a58c9ae961e0abb5c6a42d7c90cc720cd855758d4b1b636ff6792', (0, 4, 0, 0, 0, 0, 0), 1024), (42, '75d6cceaba0daad32d0c6e65dc7e1c443927e05cffe2bb35d5e392a8345900ab', '774af5b0978c27bea8048512a103da7ccae1f74dbd45abc066cd6bd2015922cd', (0, 4, 0, 0, 0, 0, 0), 1024), (44, '31ce73efa380dae2dd2268121aa1bb77817665f275df52b052490bd376c04b74', '183820edea912d644ccfee38570482991eacc7fec71a93fe793d2e75d06c368f', (0, 4, 0, 0, 0, 0, 0), 1024), (45, 'd92ae0f1e0766bc6c00f876b63eb8d5a321a6fef283c4bf0c87005e461eb65bf', '0b14f6c961064f7890e02991393f88bf35b804737f844da73083535dd0c5c13c', (0, 4, 0, 0, 0, 0, 0), 1024), (46, 'aa84901830537d72b46ef72a6e2403a4f7480280a49aa7f48a055ac7f9c023b6', '26b30bf38b74ea54a2baa95c30d641dbf2fc5e2fed27bab4313ff5c1770c59cb', (0, 4, 0, 0, 0, 0, 0), 1024), (47, '323099f9e9b9ed33ef71a78277caf8dabcdb4a9f98241e650037ca4a00e86387', '5094327f228e2a2d010edb087b920b87a1363fedd2a7836ab012589a8231d313', (0, 4, 0, 0, 0, 0, 0), 1024), (48, '30ce0aae12d2a8b72597f6bc6b1227be235e436e84df0321ef574099801db171', 'ecb68f05d34ecabb443cf14de5ef9ab675d5f32f3e6dcadda25ae9191cf5b7ad', (0, 4, 0, 0, 0, 0, 0), 1024), (49, 'c503e3acf18574f3b9904d1713f305c28db96ba6978ec19e69b7064e16f884c1', 'b63d185ff2cd2223bd6962b12b10342df4c5a4c25fd20017d2d9f335c35f3607', (0, 4, 0, 0, 0, 0, 0), 1024), (51, 'bbb28399530c0c0b33c8f47ba0bac04bb90b1a9b461b34e1ad0395a18a1fdd6e', '6a917895a313fc1d3c161c28fe39970c10bf2344cbb62e6eb7e9105c7ef43f62', (0, 4, 0, 0, 0, 0, 0), 1024), (54, 'e30438681e471e9d52f748e4bf8bc100d79b13b4a09e4e2e4f45483a5ace3dc4', 'fcc029f7bc311b6f69c64c8e2185db6ae6cd60af64806d94f7b617e3eeffe32a', (0, 7, 0, 0, 0, 1, 0), 0), (55, '3ef8e59ec69c927de69d044c631453288293626c0978f0b95006ec7533ff4502', '8c932064dafe90dca40312b44c5b63623c8c7e03bb9b38c4bd9af2f5701f7bb6', (0, 4, 0, 0, 0, 1, 0), 0), (56, '949d3e688aefeb89e4879fb6d74eed144b3ab1c4aae62b10db0ef21139259dca', '8f9ac0144028329f5c649c031608b8877efea748cdbded0d7f41d60f9be49c52', (0, 30, 0, 0, 0, 1, 0), 0), (57, '921ee7102ccd0e4667edd2fdb546cff55923f9a89e9a2ded93c1994a9d033b93', '929beb93dafed9e676e55f07919839643231679384020a5ef9c2d02022a5dd80', (0, 4, 0, 0, 0, 1, 0), 0), (58, 'c6a85997bb48075e3027f1aed4541819d321c567d0ac671906b00e17e1df2678', '061db956dceb2b291e1a4ceb3c5b7e31c368e75b34411953402e339ef566e6cf', (0, 12, 0, 0, 0, 1, 0), 0), (59, '0bf13492a2da26fbe63a498312ae8ec0c4e35db5a8c79473896b4b9be01d5bc9', '10b57fb1cb37d110309dd64e22a154bf26bd98526cc1ea5307b2f2478cbdddf5', (0, 12, 0, 0, 0, 1, 0), 0), (60, 'fce2aa8b55c5d626fd97b3ce3f4041c38ba44b72ac2837fcc56c4c6390d5420f', 'eb9a67720d1082f33bfc5cf3a41ee6d297e994cf26013dae0ad807a474fa44a3', (0, 5, 0, 0, 0, 1, 0), 0), (61, '2da810f86ca64dd2e6b2ba5f03ea6c57a47dce74780fa58af35e0cff60a07bcd', '0c25f072d4afcb52fa48266177111ca90bc4116c66473170959aae1d57db347d', (0, 33, 0, 0, 0, 1, 0), 0), (62, 'da49cc15932ed931186df410d25ff4749ad2c98404dc23e8e8579907469baf90', '9ba1aff538624d66b608dc4496b2fff57029cf13908679bf2647b731270b563a', (0, 33, 0, 0, 0, 1, 0), 1024), (63, '1ce2f7ac5dd358cfe7f81dca8018a5aa7267e170e6b7f370c5a9ce7635d6fb85', 'bb629d6c832b73a127f1623867a2bf2f161fa0bb185dbecb632a878621b8f78f', (0, 4, 0, 0, 0, 1, 0), 8), (64, '14b4753df795a491fedd1879ce1e79923ba0a10499254b60596bd543d2847992', '4c843ba015bec815ac52116162559ab7b4b4efbd3b86f7fcf38f3d770decace6', (0, 8, 0, 0, 0, 1, 0), 0), (65, '7dc19cbdca32333d7bb13841eed9738e979997aca964e71c0f9da6edd2e10b5f', '29ba6d44f32304eac371359bc06eee8c0523593da9fe52e3bf604d015fc1f88d', (0, 4, 0, 0, 0, 1, 0), 0), (66, '85b1f6b0f144445f973aaa6a60497ca7883803f43f68738cadc7516caa135d0c', '73f4a5b3c9b38e4f3123188d4d85a7933ee5fe2f77f8ff04e8867b0938c20f56', (0, 4, 0, 0, 0, 1, 0), 0), (67, 'bedbd1df49dccb8db7261a079e3b1c8f1a84745c3fa01b0cf4b8b2635a768014', '1df42c2c109d318c72fa81d55f2d7081fbbbfa95a0f6b1d7322ebca6ce03740c', (0, 81, 1, 0, 0, 1, 0), 0), (68, 'fd18bbb7fe4d4c00eb3489f6a723e9d3589a179062abc4ca12346419c4f99570', '0cea6a1903da97cc21a0195aa25a8fb8a92ced512c8c101110ab398f77f97992', (0, 7, 1, 0, 0, 1, 0), 4), (69, '339f7ddccb2ffb1bf9dc65e66dab49263f1fc43922601672db4b30da54777dbd', '2333bc1b8b00c4cc2a20e83c7a69796474c7706f20264054c52b1bc4e3121960', (0, 20, 0, 0, 0, 1, 0), 0), (70, '249be77dc82cd49fe4824f2ad5474269a9be68ce1c138129c9d2403e697fe305', '6a437202c71aef0b26e8534eb5b1af664254fb23aad0edfd5ca943c3d22b7578', (0, 8, 0, 0, 0, 1, 0), 0), (71, '377b7fd85891b5ead88a485d59403449d5820d980707b797336a9baf82c6340c', 'c661f6ad0f10b0c5d6de1630276a3958786dc474b39c9c7caac1507272770114', (0, 6, 0, 0, 0, 1, 0), 0), (72, 'ad64356e6a06ee0cc515d9a57a08808ebb92a58e8f2a652aa81edbad07903bfd', '1cd18e862c8640b4568b1425a7df4ee030ff201d45b2da8f9f222d2987494ffc', (0, 9, 0, 0, 0, 1, 0), 0), (73, '4e60818cbcdadc1837f0cd2e94f225f8156ec95e6b80d1303f88015e5c2694b7', '36d259c3fdd389b262a465a540a9bb7f356a5892006ab8724def91847ea38761', (0, 9, 1, 0, 0, 1, 0), 4), (74, '86a90d61b0e6bd90b6e5bb3f11edc95203044b7c239af2c09961ff4c6e20157b', '68be6ee532d4abe6f97eb746c3ab8aac22bb60dc807146bdecb7ac7a1b33fc3d', (0, 4, 0, 0, 0, 1, 0), 8), (76, 'df1f893ed0315cf3b7dd328524aee3569535a475eb0752203c578b3c0d638ae0', 'ef5457b2ab9e011093f47f104fecc94e5b36ce729fdba6fbc8b0ce316c2e8f60', (0, 6, 0, 0, 0, 1, 0), 0), (77, '4c723defcaf5c2eafe15c7ca8cc1f0fd7224e9431dcb6ffb8b6cc82104333b12', '0805c120e1147a250a87ed8752265b3bce7a76c44e9728dec1d11380e21fbc3d', (0, 4, 0, 0, 0, 1, 0), 0), (78, 'a9988567e0a2548c799645aca96e8a4160d79a3f9f0ee671abe8f6c926389fd5', '39f16d8239687a4d250ab91a96e10d946f82e1d9d039258fb35597c087daf7e2', (0, 7, 0, 0, 0, 1, 0), 8), (79, '8a3b7df481be8d27d938ccc2c00badbaec26566ff5234571b843c578cea164bb', '6320104b491ca645120e8f99589ce663ff1fb337ba80066719a011bd95320303', (0, 9, 0, 0, 0, 1, 0), 0), (80, '072de81c7c582240a8074afc39ae5b0b9b91901879ed33ff32b1ac7477f68ce1', 'dd4047ca0bff110e2c381ba1b7c651c444c9cb52761dda4c39c30bef5734b7b3', (0, 5, 0, 0, 0, 1, 0), 1032), (81, '9c6e738eab254beb9d2d690516d59b799c2560bb36e777faa43c22bdd584c357', '17f7253ec7e4e09f68371192fded2b5241a5cf85e610e5059b1d49e878fe1898', (0, 3, 0, 0, 0, 1, 0), 0), (82, 'f741fc085430b335e5e0667614eb6fbdd4d6ff36eeb34c4da677265dd8e42da6', '398d2fefbbc0ccab66ae4d66b0398cc936f8c4647c06b7e6d423f0d2570e45fc', (0, 4, 0, 0, 0, 1, 0), 0), (83, '325e1b756613c7c77fce010b4e22fcdcb9478bb2a7a665c948673e8548041e64', '90139c20a9a7678badb0ddeb9aafd504c935dc24f5a53c3e61ccf866e4479572', (0, 6, 0, 0, 0, 1, 0), 0), (84, '78da8e33e7db73cf434fde72166d658d71c0fa3fb9363cd0ea3c7abe19cff606', 'a1a3e15ea444d7af2f54c890f24afd07f71d3804852e0cd95de3865529eff607', (0, 6, 0, 0, 0, 1, 0), 0), (85, '705ad472705da6d80b3b4d050c640c9ffcc57841f683cd9252b377031c90090e', '8c9a9f83a8184a22e166eab8f50f66bcf21399fff54410c202548a15fbe44ea9', (0, 6, 0, 0, 0, 1, 0), 0), (86, 'fb0fcd3810218b4988d75da1e2dc0d07ce1f88ff271daf1036fb0b91251fcbad', 'ea7eb24446771f1c68657185b831b4e0aa157b92adc5b9bb19bbe5cfcb7e30bb', (0, 65, 0, 0, 0, 1, 0), 0), (87, '8c582b7c39e65af1732cc6d16522a83aefadd72e71401f189bee23e78179ad1c', 'cd6a0769a2cef69ae18191750f5ea927c5aefc817e74d4d57866c98642ed0de9', (0, 6, 0, 0, 0, 1, 0), 0), (88, '8ac42a050c3fc236916c55df795f35fef4f635eee7c951f3f83f8e7d6ddd699b', '024de6799bd2b8005f7ce4e3f32eec9cd019d7fc2489776c57b863d07cdb8fb1', (0, 6, 0, 0, 0, 1, 0), 0), (89, 'a39bf854376fa54316dae8f9d6664a71a590fbb98a472c051e140f24a4bbf7ae', '08acf42ba283a2197ff1f35c2c644fdbbe902cae0a8ba478590e7d2bda6b7838', (0, 6, 0, 0, 0, 1, 0), 0), (90, '52556453e348e95dc1fe82a3645c3f7bf9e36333e7d78d659e8d6a866819e8c6', 'ed6cec23ab111571064f38e997fe9112d0fe5624629d9190eb227ffdb752d436', (0, 6, 0, 0, 0, 1, 0), 0), (91, 'ae266f57611bceec4758957293815d5a1d8d672bb3ffb0e6ebf3b50810c690c6', '1a81858956c04d88f06aca5afacc099d241828887d5a52fb4a69db285fdfe394', (0, 6, 0, 0, 0, 1, 0), 0), (92, '620d1804d2ae8ede9463a8ea1bdd9181526ad9745708e0302425f96797a271ae', '56daddd64407ca6e6631d13e16618e17b077fbd5e2a35df6994206c6dce2650d', (0, 41, 0, 0, 0, 1, 0), 0), (93, 'add325f8ad66e843ed535d79749f65f94072f970ef4eb396f00b72fbfae36fbd', '94b4d053d0061bfb7a3461234a5a14d5b3200e6dbb28d148559ed91ba787661c', (0, 6, 0, 0, 0, 1, 0), 0), (94, 'df7513b30d3e93385013cde7e07a84e6f739f893077efbae5b12d37d7e3af0b8', '8a63ac9cde6d1c8e207769473c4cc5d19d5623f320431864a683bd368652da20', (0, 4, 0, 0, 0, 1, 0), 0), (95, '2f4f06907dcd4642767a417d3fa5d6dbdb7a0a197c810e5836faeeedeca0f4ac', '89c1ac9c946ee8905a875837114528e97eeae35e03be3190584b2216af43e4a7', (0, 6, 0, 0, 0, 1, 0), 0), (96, '4731462e2004eba487112053f93e642df47048101f4bb81703fecff7b2538816', '433210122e8149972f64054c54b0ce0872e5f15a3c5835aab57ff1a8e6d071b1', (0, 5, 0, 0, 0, 1, 0), 0), (97, '6fa10d16f98ddeaf7057b0d4c74028dd73fb20c97758b54673e567fe07d6f36d', '8787a0a31cffb73b5ae183a6c2567704c915ee2ae67a57876f640dd8d3c6e9c1', (0, 9, 0, 0, 0, 1, 0), 0), (98, 'a49ffda3f0919f528a3598fdd942e83499c33fe611bd30174522d8523279d0e3', 'cee8149ba03ed44e83b6c84a12d7153c336f049728d2af952482fee8538c3d3a', (0, 5, 0, 0, 0, 0, 0), 16), (99, '9f89457693076a9f2c4d1552a705da6906aa61a243267667f87dde8cb2234641', '7c316193a4d49e70b3f552e4d52573ecb5b8154075f049cb30c9c2dc9ebb7c90', (0, 8, 0, 0, 0, 1, 0), 0), (101, '2bb177630b6c344e2c037071f31609ea8a38f2a01088d631765e3aa7a6ee0229', '30b13164c3c205fc7e3fe86ff9c67f0adb641a21c06a9170fb22c932ae396e27', (0, 11, 0, 0, 0, 1, 0), 0), (102, 'ac1dc01462a1bfffcd7719050211e12cbee276eebdfb8ec876419e021fc343c4', 'f93f36ae30dbc07243b5ca8e060dee3713fc60968a9475715606c54fa48b48d9', (0, 42, 0, 0, 0, 1, 0), 0), (103, '3ef91d0458c4fd7e0f1fc3e1ca06799ba5a6b95943fe8b3ac683dfa155dd15f3', 'd14dd1c35b4bd3b8aca3219fd3627eb7f3eb49cf6b4c8a7ca58b91fd7a190993', (0, 21, 0, 0, 0, 1, 0), 8), (104, '136a0e896f616e9759d7f3cf9ef2729bb3d9b4809d6be8248a37fcf8307d923b', '99b4da5f3bd7cc4483f3d892ee9037b10a1da26ac5bec374038cf0bd4a52e1a7', (0, 9, 2, 0, 0, 1, 0), 16), (105, 'd28d242752c2fffe96ccb8f34e8c32abe6f1bea32016ca96fbb2060ea272ce4b', 'e045f94c235c7adc50e77ba2a579c7bec41b496b6b47c3a7845f7c1e19959a88', (0, 5, 1, 0, 0, 1, 0), 36), (106, '5eed931edf60ef5cbfb2221a6a4825a9c7bfc1f80e4461a0507d8d6ea514118e', 'ba2755afc0e6c6705326711fd218ebe107a527eccbd6485155fde98ed000bee7', (0, 10, 0, 0, 0, 1, 0), 0), (107, '84f53862282b85be4ae9d277d4ad8cbf678ff588889b35cf7bdbe0e8773b1361', 'bbbdfdc16cd9ef099e474f55a4aa344103c01853727136a76ee165fa9d1c72b3', (0, 10, 0, 0, 0, 1, 0), 0), (108, '6ceef65c4c9f51cb988561e5f27f3e85c721fb663f6ab35f49c0b4aff044c8d9', '703cdecfa6951d9ad258f615ab96895750add3cb2d95e3727837b78709975de8', (0, 7, 0, 0, 0, 1, 0), 0), (109, 'f42ac28e5415abea008e349796e1d28f8e9bfda7490d02b374357f0ef091c43f', 'c44b3fea7bcae8a4ce328b457da171e8debf553cbeb6a049817975b8e050e3a1', (0, 13, 0, 0, 0, 1, 0), 0), (110, '02a82741f7e9a5651d44688ccc6d3401493bb5d7e232e1d6e6b977e45e6c4ccf', 'e53552962891ba36aa2e66d031b480b594974e2e0940555364eb777873bb1f6d', (0, 12, 0, 0, 0, 1, 0), 0), (111, '27b2e96eb7040f8efeea9d4917cf66c3a33e04d20115af01eddf0c6d27c3e9a9', '5571ed1750bd1e77a0e4b5fea6e9afb3f2eb390a9576358c9aaacd04d3f60de8', (0, 54, 0, 0, 0, 1, 0), 0), (112, '0c6f1c6422b8d0a5293666a3b63e58387f54d5cc8d5cdf65c7f8e1fe486c1a13', '639803a2b1f8121cdddd55696e84f7aa30e1a118b450bdb29c5791199cb1bf33', (0, 5, 0, 0, 0, 1, 0), 0), (113, '005940d39f9485282c3e450255c04813f2d0ce8bb073a44fef6aed38c00a4764', '241ddcd9f31e2a1fca405326017dbb8333ce174198e887f0f96387c29f0d365e', (0, 6, 0, 0, 0, 1, 0), 0), (114, '404e96978424d3afb4f83de022de1ef1f80b7dcb0c76fba20818d48b7b464ac5', '1a6c3a3446cb1d693cf6b62785e2f6d8f9596305aff474dd2b31b2d8d427593c', (0, 3, 0, 0, 0, 1, 0), 0), (115, '389db092e7df4131e204dc71f6da39bf1a1a57e10bf8ad07d9ef74a3ccf2457d', '27e23d8e5ad285541e13e4befc51d39739354abe1f71a348de08a1c88a54a124', (0, 20, 0, 0, 0, 1, 0), 0), (116, '337e46e05cffa4fe0163a40525ea34466c30a6dc42b1a227afa3e0997519a30c', '704402651b02a1454f17d445fc7dd716efc282d059407126d58ef30a47e807aa', (0, 11, 0, 0, 0, 1, 0), 0), (117, '37f308dd2a3abe7ed307cc1f845ca6edb251befc5b1446bc92bf6bdf571d55f9', 'df9f92ef26a35d4f92cb8a73415dfea8dadaf294a03e60e4d176df82f38d17c9', (0, 6, 0, 0, 0, 1, 0), 0), (118, '196f810caa0b6d72da28c4e2244e89ab4544147f2317fd8064610eb927f09e8f', '9616afebd18b93592a79d48cce6a841604593ae90563f0ec5554a07b6952d6d5', (0, 4, 0, 0, 0, 1, 0), 8), (119, '5e5088c2a8acc751765c61480f9199bced739fbb615d6c6c8285ee639f41f3b9', 'e9d2b03f95573600e1c13124ce618e3142ed2c538d164595bedcd4408b8a4e4c', (0, 9, 0, 0, 0, 1, 0), 8), (120, '010ba24b03463c5d6ba705c9ce7e6b8a254b5093363a3cbb21a3c457c77ba083', 'eb8d28f85e3fff74434b29557c4fc66b6039f8f92d3e812492426a54c8368a7a', (0, 3, 0, 0, 0, 1, 0), 0), (121, '6fd6cbd6209b33d9dde7107c9ac135d8ceb51bb9d0d752dfa3a6a6e4cc7ca21d', '39d1936831a4d3f2bd6e088db28a10de4458d823f652c36b2c808bf5b978c48d', (0, 5, 0, 0, 0, 1, 0), 0), (122, 'a931d34b2834fcc4c060ce375b8ff03518f47cca16937cf57ac63247ef07dc80', '85dddfd165e6ac37b3229c3b1c181b92d1fdde68fd5a46acf8b14696c9729f81', (0, 4, 0, 0, 0, 1, 0), 0), (123, '15576be2224cf8957dfccb71c7021214199f669f5e5bf38131c510d00869256d', 'b6f98de1bfab7ed76025357018b57593bacd2d177985cd04bbd2a5059d3ea92b', (0, 4, 0, 0, 0, 1, 0), 0), (124, '5d73e152e64414d332d73d1e0fdba6e449ea3992e98c1d593778726caa93bee2', 'a076b203c5bd01082c17de903fd872d282d223aca47830047183228010c64def', (0, 4, 0, 0, 0, 1, 0), 0), (125, '0daa8e45b85f9f0797eb8a46501f242a32ba6d978f422f2bb0ba72680d9e0fb9', '9642ff07d4cf9c5ac4c8cfc64bb077861a897a66a887ecf130bf34c253a76b87', (0, 6, 0, 0, 0, 1, 0), 40), (126, 'f9cc2ab6f76f55451c9d71464a00b00c9308e12967e5c237a27b73c7b49784ec', '62b6375ccb0869ca7c26ccb1e5049de4c4f272157894360b50cf8466fc4c1beb', (0, 4, 0, 0, 0, 1, 0), 0), (127, 'a77aeecff0a8606ca7fc58bb5bd54810a39b9035485565c33fbd7e0976d837fc', '8c5d4286146ad62fc1096981700ce1c22a167708926fca01f9ca74f9bb50bc19', (0, 3, 0, 0, 0, 1, 0), 0), (128, 'eac62c777c52e7d97e44e716d6a05c09327013830f187b8b05cda7b4574df053', '3fe453fb193bb58f6f0505dfb1151230935380b5b55e1f9864261c2aafc1bec6', (0, 3, 0, 0, 0, 1, 0), 0), (129, 'ad535072a916dabf25c4f7b6fd23a488d0f154ef655fcc094191172186c7d0c5', '7b75c1057198cf97696909a9bee176c9c5e9bcb5b03bf3ecef2f484defadd51e', (0, 3, 0, 0, 0, 1, 0), 0), (130, '4fb124c52d14be717c20925f28b8ed5bf9328ebd41f28fe6e50988c8788a916d', 'b6e425bb136422af133754814046a640c1573349755c63130c424abcee398621', (0, 2, 1, 0, 0, 1, 0), 0), (131, 'b99ed41e8f7e8070e4eed8dbedcb1e065032e10abd9f56d42fa4b68773d2e03f', '5822fe21a941bd0fb7fd80a28abbdcc26f12f01dcf9f9062615899afe6ddb221', (0, 12, 1, 0, 0, 1, 0), 4), (132, '09b5176a3f3d661efb6aa9fba2de85db98391cff1d9428adb826e1cfbfb9296b', 'd884c7a2d8adb5568c1272d92b4f9c62707f4226cf9e7b22e7b957c7361e3c53', (0, 4, 0, 0, 0, 1, 0), 0), (133, '9033b9405f322d10e2d317dd803cac6600bc1952b0792848ee5d02baf614af21', 'cfaceefb11e91593df1efa79d291fa1bd25daf636ed58ff3bd43e7ffc2125fe0', (0, 761, 0, 0, 0, 1, 0), 32), (134, '13a662a36b518668328e046fa2dd88e7bffb6640448cee2a8fb3cc42714b8615', '0c712225ccca9a70bf83f2ac2f52a268c858c7df3b3df196f1623239d80d3c09', (0, 4, 1, 0, 0, 1, 0), 4), (135, '0adc331b88f3dd75a2954b7a0d51e94cf50922bbe272ea0b4131361d632347ad', '08afb33db600d11fc89b98fac4054f19d5d3e0fe527063116150e1ecc2d2377b', (0, 18, 1, 0, 0, 1, 0), 4), (136, 'a014a4358aadf769dee1208224d7e0a45ad5a29fcb341d065253db0e180c6f55', '5f10c46dc1d226f2f1079d5bfdb658e130fcdb1bca049f6d5f1e6e5e379b9da6', (0, 4, 0, 0, 0, 1, 0), 0), (137, 'd4ed558badac134f53443c9e7e316b27238b653f0069ec0b172ee66c4c9c4125', '471f92d12385192f3c12006295a25cef335a711b071f9a146047ffac53a29a9c', (0, 4, 0, 0, 0, 1, 0), 0), (138, '4df1d5c1122a1d330a00333a989a34ce7409b01273e74660eeefd5f6134e6f2e', '696942c2a488c9d7428e9ca5f12ccf03b52de01dcdbfe4d4751d392f0491ae16', (0, 1050, 0, 0, 0, 1, 0), 0), (139, '8d76c63928c449543a6892b9e220025bcdbb8b6a372ffec590d94ca0698213a8', '1218830a93538a4f730d530138e945ea6a65b45e099ee7a9ea538a05141babdc', (0, 6, 1, 0, 0, 1, 0), 4), (140, '18355983a3d1cec008964d2ec6cb80ec46edc299e9f0c4a084f7189a28171d45', '1d5381dfe8e275d2cccad007b7e022e8950921309ff296d09d054c7a54eae087', (0, 124, 0, 0, 0, 1, 0), 32), (141, '3e7b7b77744ddc39188770475b339cdbe80b4d56c7976b7202d778d81b2a2d02', 'fa49762567dca44e8ccf327f365d250e04c482bf7a4ed0ae7d03659b09ac656f', (0, 10, 0, 0, 0, 1, 0), 0), (142, '72f7e949cb23370e7e19406e96bb1e57ea1e16074dc91c0bac8b278e80b2e4ed', 'b8381291c9b3c859c5b58e75da8bdde64b424344054893c774c68c3c443d7881', (0, 3, 0, 0, 0, 1, 0), 1032), (143, '14efcce6a74d6355c09d6e79158211cf0829f74b9f4e70a07ed82710255aea22', 'c78d05f20aff3bc95f024b19e53f72998cfc5f69c42b126c49dff8b1b271bc46', (0, 2, 1, 0, 0, 1, 0), 0), (144, 'cfa6b0423b665bb85ca316bb12c9fb128845dfd009db3d0a8ac19c652f785f8b', '4c843ba015bec815ac52116162559ab7b4b4efbd3b86f7fcf38f3d770decace6', (0, 8, 0, 0, 0, 1, 0), 0), (145, 'a9e47b4006dd05163aa2ff91a9aba47012746c11514d114ec83e47db4d8834e5', 'f6616e15e530ed552f9daa2d3ce71963947c6bc7c98c9b64fd3e673fd02622c6', (0, 3, 0, 0, 0, 1, 0), 0), (146, 'f1f85c5836664751bb81ed43925325c113ca8ee6e7fd38186fbeb84be3142089', 'e7d0ec50f894260a12431bb6934551cda0d7ae42a0b30ad2be25be4e3ad7b533', (0, 10, 0, 0, 0, 1, 0), 0), (147, '41092641425bb6be454300829e0688aee73ca11d9f6ac294cc896a2885fb5d2d', '5ae134779aa22c2c04b691d361bc1f3c004c354e81c7ee166ea1c6e848eedc4f', (0, 24, 1, 0, 0, 1, 0), 4), (148, '054e50292ced95f0d3924173ebf1d460c7d0bb43c67b76d2c8d28452215243a7', '87e5d907634fa7c66fa09419c0edc426bc4e301a2d81f48b9b796b179978bf07', (0, 4, 0, 0, 0, 1, 0), 0), (149, '6be0b0560844565b5966c691ab8845a74a4ca1b0f85b794886abad9fdea23f26', '0b983cca55c555cdc0e919ed5ecd0e4648f6e303f9dffeb449f1ad760d4f84fe', (0, 3, 0, 0, 0, 1, 0), 0), (150, 'ebe484e90dcea75252ddff437f5b6cba4b8e0803941cfcc57f33391e4cabdb70', '782d726a263ba7b26cced612af97b80035516df4b0cd788524e7b2cebc4e29ed', (0, 3, 0, 0, 0, 1, 0), 0), (151, '6e41f984433f6c2095f84504d5bb4071cd67a0a1d2cd43c51e710549bdaf9031', '8b0c60346f39f816a075d42eaf1bf73d7634bea907ecd25b9f4a7806a9a9e37b', (0, 4, 0, 0, 0, 1, 0), 8), (152, '783eb0fcb2ed692ee9577afde58bb3fd5c7632b95fc6107157ca2c9fd6f9e127', 'cbf042980f79918d07c46817fe18ed0db6a8e55893dd7347b7cad71e3e5f65a7', (0, 11, 0, 0, 0, 1, 0), 0), (155, '4f44650f1e8f48ca34ad6917c281daf558d1d51c44cf814f5db1c296761cc7cf', 'a07a198ca727816296616928237bfab6571f211750d798030b3b7a3f4a5473a3', (0, 3, 0, 0, 0, 1, 0), 0), (156, 'edc8d5b3447bf744d589c8cc5f2026ce5d235cbe222cd8f7591c3cda6564fc82', '6e3b73bc5dbb7f8a108ff5d8459b07da04062e822c662339416525510696df36', (0, 15, 0, 0, 0, 1, 0), 0), (158, '824567bc219f584a4c68d0d5ba0beca2cfb36ff09a6f6a8b46c287411ef760e4', '697b463be3cdbd9ffc8f4194fd5019a69ddf95875fb703d78b2b115cc9e740a8', (0, 9, 0, 0, 0, 1, 0), 0), (159, '919ab0266ea3f156e5a33a1168634069e9c17d943dbc2475c7189e0587a46aad', '958548738d4cf76a37f7e01e6a6974ea8a7f904ee05ede2424d6bf7be89eec17', (0, 4, 0, 0, 0, 1, 0), 8), (161, '0417f801e44269d978f0f2a4a50958ea7666f68919521e9a2e4ccbc7e1602b72', 'f3d05e25fac80f9379452bc376299cb255a16cec9e91043feb3df067fc61ec9f', (0, 9, 2, 0, 0, 1, 0), 0), (162, '4873e4e63abe76b2c08ec8103cbf6aff9f9c9eccd7f44bf6c8cd1cc6fc7c53c8', '9658b37fe66794c3fb76b3605640a53dcfff4ef3b9e49af870142ff27f2e5a30', (0, 10, 0, 0, 0, 0, 0), 8), (163, '894d6e6ece85e8315ef2ff3c33c509326d1d1dfedec2fed9a5d45c7b06c9657f', 'f894dd6ddf893496b551b22112b8e6be8ee91a87a1fd89d3fbc566fc65f22e85', (0, 8, 0, 0, 0, 0, 0), 8), (165, '13835b4bfeaf4818bfbc6664ef2eb312be3ff9e194778b1639b3363204ba6956', '821e185bd9dd8f31d1c0e4acb240eb8589ff5ad82e584b0f620a80cb16afb239', (0, 37, 0, 0, 0, 1, 0), 32), (166, '4e2f132b7e689192ab74da08b0b706398b400cbd7746a4d7af4758f058bc88a7', '3de5372cf95b66a344b258a046b1b298b20ecaf187637f4d59f50017836a90a7', (0, 8, 0, 0, 0, 1, 0), 0), (167, '33f7f4e224d87ec22d3b922fc6ec43fb283e3fa152da2d6ff6c28c8e4cb9d7b4', '1c739eb05d8a462c286a4e9dd02f2ce5485c6fa3529244e9ff9b13a3671aa557', (0, 11, 0, 0, 0, 1, 0), 0), (169, 'f53a99a5ab56fec2c1d14ede3656016c1b4167ce2ef6909bb0fdade59a7fdacf', 'e4ce59f9fbac44349abab87279ab658f6b4614916bec5e088ae3be9323e193bb', (0, 4, 0, 0, 0, 1, 0), 0), (170, '24ca598d86b6bb006017aad814ad91d8b64c41fccdc3c87df7a23f3195415f30', 'ffaf0a20a201865e143aa27e57a83bf69a75547729a65cd3180bcba4f0f29ecd', (0, 3, 1, 0, 0, 1, 0), 0), (172, 'f0787f7b11f07dce77466d023faf0e23c5976f5a3696d935917b9677c7dff86e', '031d4427a99f2f3f6cac18bbbf308594a67e4f47d10f4896fdec446505b040e0', (0, 32, 0, 0, 0, 0, 0), 256), (175, '4ebbe0b8a4cdf5576fce7dee65ee44dc6d2b9d4371c69c425565d67a752ce95e', 'ae36edff15eafef9cd3601f9fac141dc9b4f970f9c9745a7066e7de71a221fe2', (0, 32, 0, 0, 0, 1, 0), 0), (177, 'aa0bb8b3beacde900027a6546df6340a6c248fbf2c1683fd3040319148b887d6', '397ab7040786d123983b96bf365bd42016a2654c66a9099b8011cad28f300c84', (0, 3, 0, 0, 0, 1, 0), 0), (178, '7060ae9b43bd941490d8f4e4be444e652aed1eed2c64518b816019cbc221f8e1', 'f1d3b6f146a9f11a0f07827b9bbfa3017d7fb1a420d37acd321ef56ba77099ca', (0, 4, 0, 0, 0, 1, 0), 0), (179, '9fcb4d5e96aae095aba09ebdcbddd8867bec62e1e61f3720be625ddb220f5f0f', '4c843ba015bec815ac52116162559ab7b4b4efbd3b86f7fcf38f3d770decace6', (0, 8, 0, 0, 0, 1, 0), 0), (180, 'f35ad28622486bc939bf2e8823b7fad16c37d45d20fb2a758321084f5e97fdc7', '650407243c3cf94f412baf3fa9f1e081a9603772d5b6cabbc4f6715a6c9fe89b', (0, 288, 2, 0, 0, 1, 0), 32), (181, '740e13c13726a60d218645807c5b91178e093ee54730473840b7776b4db27118', '69744faaf6d5e27e97ccfb576ac8fde2d4d175cbf0885a546f741d90d01ee856', (0, 18, 0, 0, 0, 1, 0), 0), (182, 'b03c6a1f785c4f07540c4ff4a989d646e1a3bd26d4b296135739147cc7bac8c3', 'f8b335839e2960b80f9183891c56864ecd17d3e6bba8e8c0a463a4ffe3def7b2', (0, 95, 1, 2, 0, 5, 0), 28), (183, '58e616499ca66f081bfe71481362037154415b874f6b8cc3197c1492721ae90a', '2460004412100eea8e96b98f14d3dfb4e22a6628654e5431d14f974c6201ca18', (0, 13, 0, 0, 0, 1, 0), 1032), (184, '6ba48a13bc068eb9c6f57c0f34f43b222418cbcefb0a7ad3874772f6302eb9aa', '219f4b5e57aa37029a6070c3f07746fb6feeb3459ba6ddc95e59248e79d94d56', (0, 25, 1, 0, 0, 1, 0), 36), (185, 'fed868eda0615c0ec50249f02e39e19ca9e98679b1b3673d66c3e806fc6836cd', '6ba231f5377e0b18ef7ab0c65ca895708e21f1abff5999b24629436b0ff77ac8', (0, 3, 0, 0, 0, 1, 0), 0), (186, '5f23f2b0a2a78a903faa092a9c404574c6693afeb8801eda7c3d8c9a6983d784', '1cdf52fbbe1ccbd175c365d2b8e63f46e590e74aff23fa6a44a6ec51522e96db', (0, 4, 0, 0, 0, 1, 0), 8), (188, 'dbc72690b5e72894038504ae315fc6e0ea62bcdf5ce2bd71936e32a0d7b40f2b', '3fafae919f99dd61e0c6f33a703fba8b8d7f242f5b6df6834645e5617e133fc1', (0, 4, 1, 0, 0, 1, 0), 4), (189, '2d77e91e870fb3301ae33e7aa2c54980cda972de39fb4d6a40281b2b2b8e9bf2', 'a20fd853c4514049964aca176d4198d58802b28dc481e82cb57f2101b2c7701b', (0, 5, 0, 0, 0, 1, 0), 1024), (190, '173a8ab355c00fd6fc758f2fe8e8ec5585cf095a69fb5b9ebe0d0f20deee2849', '93b42c8ee33df072842141fa9218dbf264646db91290fba0cec6b4401aeee08d', (0, 17, 0, 0, 0, 1, 0), 0), (191, '8f4032beef7c18cd9ec09e9e16a78961e4c53e24bbfe0345e2ed1d0f55a52220', '3e663c82d1ccf9748ed446b648ec21a7dd6c5895ecf4a95310a60a320ca55858', (0, 6, 0, 0, 0, 1, 0), 0), (192, '8243f9db94b2b5e49f65eef67a87932bf60bc48644a08d6c4b38bb55d5316379', '472694210ae3770970a33826b283db03ecec5a0fcf3f6df76eccb48695459bf5', (0, 4, 0, 0, 0, 1, 0), 0), (193, '365502dcaab76a4f76b7ebc00c29d6917ba14126a44d0b6329114cbb9b2786db', 'fa555afbe97fb4f4866084a8838cb66ff520aa1adcd211269b2708afda4bc9bf', (0, 187, 2, 0, 0, 1, 0), 4), (194, 'b3d07b8f50b940b0db587ce119182154734ffcd4d2f7d2976a6c65eef8f6ba5b', '97da1160af5344534182e72502978374d20875d32c6071cd2dae997be604f7f9', (0, 9, 0, 0, 0, 1, 0), 8), (195, '59824a2de9bab8975170d016eeb58f82a3e3c2cd88a97dbefc877017bdcad49f', 'f5d5b1e9df84e5bcfea5383a178c9ae11873eb7810e591aeda19353d3678fab8', (0, 248, 4, 0, 0, 1, 0), 0), (196, '57f17963df8999fe03ffdde914bcef31fd757e9691804bf067741e6b52b19add', '345bb942f3be1fe234cab09ddc1df2c443cb2e84aaf5743c1862cf2b4e8d5066', (0, 3, 0, 0, 0, 1, 0), 0), (197, '8bef2d657fbef3f315b739f11e7f5b9643e73918610c58c4f85a47b4c3f2fb47', 'f2e071c60389d6495fecc339601c99ddd3b2f1c8ddf2ecda00707c814da3b482', (0, 4, 0, 0, 0, 1, 0), 0), (198, 'c7d3e9e1c7b0074c0ce4e72cf91319d90fbcadcab312ccb07c071da9fa7bdb7b', 'b06168285908e84b8c7a233d69fab67a48e0be6451a604e7c7e247847ca4ecbb', (0, 4, 0, 0, 0, 1, 0), 8), (199, '5ddaf3bb80f9405b66bc24840777b662418028a25ae65eaab3bfb0699b8902bc', '746a0b1c98dafa3f96769e200a23fd10dacece300b312d111d19bb65c85c3d48', (0, 12, 0, 0, 0, 1, 0), 0), (200, '5ba346be3381df85e86237034524c247f46b8bf21f7a4d645862d63eb04aa465', '3a38e953c2366359670fb41e7efae2d8a818ac12615fbea6f9d0614010582e39', (0, 6, 0, 0, 0, 1, 0), 0), (201, 'cba8639c52ed0cae946c650bf1c0966ea135b633bc225fe141887a48c4d92275', '76bc1a982c7ba16e8f95c13ba83f20b35480319f7b3c7bda19067e9842817891', (0, 4, 0, 0, 0, 1, 0), 32), (202, 'c56a439224e7640176cde8c5546e24fa5cfffd516b0d30e79eb35513d19311e9', 'afb4afae9175f8b873ac13e1d21cea0997a0bcb40c3598613a834490058cb562', (0, 6, 0, 0, 0, 1, 0), 0), (204, '5e98d97da9e7e9655f92c993c6861569d74be7e4adc0c04f2eed40ba54ef8850', '0f323a1d14a21383b68a9d4ac3c5774b8ccb0158f8c181427f5c6c85165296f8', (0, 28, 1, 0, 0, 1, 0), 4), (205, '97624e0c7c601a8bb1e2ff5bbe2bc80c1de24dc985635db43fa96e924b13d509', '0a84d56d5f62eacd2877fc9bd3d760cf69766a343208a9377e3680e7cb731c0f', (0, 88, 0, 0, 0, 1, 0), 0), (206, '517df1e867843437101693e2f5b5b5ed36ec097e756d4efc2f36575088fd85ae', 'a63a255ec20a935c3a3334a6645f9245db36e2319ddf1eb6bc0eab2bfe5b42d7', (0, 3, 0, 0, 0, 1, 0), 0), (207, 'cc0b955ac8764871adba3cc29dee9469a842dd13d771471589ecbb380d57dc5d', '5be3014686d54674d248e4a94e43536482a28b18240e59086d1eb71787520400', (0, 8, 0, 0, 0, 1, 0), 0), (208, 'c2caf1f91797ac58d38a8aabd839d50c06abcb3d182cc5b0e7f0476c196d9b47', '71ae6e18972e8cccfb5fe09a5e1a47ad2897e8e13c9c10029168e8fa4a03c71d', (0, 6, 0, 0, 0, 1, 0), 0), (209, '70dcc3edf0baab7a51b0482e20860bc0a0f129782101f49a069a67ec3608b669', '98f799dc404eedd94c52b1e0f18699dc0e34c5d599e40cb8ea5abc0e102dcafd', (0, 8, 0, 0, 0, 1, 0), 1024), (210, '5d52316252016a84ab20ee8f71a5ff087e3b1fe05a8c80c5e8bf556caea1c1e3', '10e108c9cf7d5f2879053dff18515fb405abf2ccef63eaaf017d9c571687a1d3', (0, 129, 2, 0, 0, 1, 0), 4), (211, 'd48fbefc7da7be4398853816a7ad8e0a88fee6b3bc0c77bddce2b6dd76b5c560', '9819815615cee4bb63cdab40ae6cc46b5956970c001ba6b27670338de42c1979', (0, 217, 0, 0, 0, 1, 0), 32), (212, '3e0909961a25167875892233c95735d6da21c277c7c84a002b5f2c964a9163bf', '97cb1e625bf94eb7ab5bf2b7efbfbb4cfc1314e56f0d2e7c67d27437f9b15d3a', (0, 6, 1, 0, 0, 1, 0), 12), (213, '4d69f0c707b3a3820425985e34ab598f054dd0f4d34bef05da8a8de763167e39', '79a1de983c1b393180c47456d6b73caab278a00ea6e37d5c6675f2dcdec2a3e5', (0, 5, 0, 0, 0, 1, 0), 0), (214, 'fb07607054fcff065e111d013bcc4c04692cee15a76508b3823e3e9767c600d8', '197fddfc1703ac425e867c1abe72f9509959c0ba05fab7ddc9430d4d2cb59e57', (0, 298, 0, 0, 0, 1, 0), 0), (215, '559cf470ca6325c8bca93fe3e7a1c27b4dd9d072a628066b3ad2ad3b5674be37', '7d8597eab679d0833d9015f0f29ed145fe4fa1a956b7c80371f85bdd056362c3', (0, 37, 1, 0, 0, 1, 0), 4), (216, 'fc79c72564d611153344e8ad3cc27f9e0a0f61a1eacfe3e32d49ace872105efd', 'ac79c9561c99eabc1cc29e0a839cbd03d1ff0e45bbecb5a2edfa6c3827c823d1', (0, 112, 1, 0, 0, 1, 0), 0), (217, '2a150c39afc7390152a52f46c2027152c00bf1390054479aa68e37bccc0d09f4', '39f71a0e53077678990e1d339a1d9f18c5212737e349fbbd61da37c3e97286a1', (0, 5, 0, 0, 0, 1, 0), 0), (218, '0130d33446d6aaa2f4e8f2451af771cc7c0e87682e16363268bc374da20528a0', '016809c2063e0f2066d11deec4fa7d563455b454fab66c3563ab5b52cccbb9e9', (0, 3, 0, 0, 0, 1, 0), 0), (219, '32fa3e56b210cce925d4cf63922f49cdbb971193e1fc60c7ad9de0d996857d05', '381cefd6ed7b22bff38372719eb71c037b7554ad798ab71b8fd605763c37aed8', (0, 9, 0, 0, 0, 1, 0), 0), (220, '44441ff837cd829a85c33eaa456affd0ee418bbe991ed586ffe429aef386288d', 'db194f7373a1f62ef7555012a7c47730ccbad0e0694f04211d68c6d7ad49614d', (0, 18, 0, 0, 0, 1, 0), 32), (221, 'fbbe69d88e00032abf4904a7f211363f66b58c1e802a5f0015d31cfbc32fa2c3', 'd2f668f77953509d0079ef05617ac9f5b5f64ed194f8b05872ad12ba06ec9963', (0, 6, 1, 0, 0, 1, 0), 4), (222, 'bc120f3b3e18a7049bb7dfd140c4ad55112cad763bd3621403af31330b334740', '3d40b1428dae32a6328ea20543abaafb72101a2652a95f43ec8757fef213f0be', (0, 3, 0, 0, 0, 1, 0), 0), (223, '64545b57f18adef6a2b58e6acefb6b39d7d8a1e945b8fd18bc21c0813b07e038', 'bdf900298963e4bd95b76aa95e96d29f05687e6ae662d617061778267b576da8', (0, 17, 0, 0, 0, 1, 0), 1024), (224, 'bdf02ed1be393725b88628cd596f5fb86dc1f45eaf97db9dee500fd8b1dc843b', '50f14ae6cfe8360cb2259ba3e93305e069036f13251d69d3cbee9e1d4775ca04', (0, 4, 0, 0, 0, 1, 0), 1024))
FACTS_ROWS_SHA="af7bfe5eb261f0b6c403b55cff27872ebeb84d3d145b417f528d95b53ccb5059"
FACTS_ACTIVE=None
FACTS_RESULT=None

# Public lexical projection only, NOT semver evaluation or graph closure.
import re,json
_fact_num=r"(?:0|[1-9][0-9]{0,8}|[xX*])"
_fact_version=rf"{_fact_num}(?:\.{_fact_num}){{0,2}}(?:-(?:alpha|beta|rc|next|canary|pre)(?:\.[0-9]{{1,8}})*)?"
_fact_atom=rf"(?:(?:>=|<=|>|<|=|\^|~) ?)?{_fact_version}"
_fact_range=re.compile(rf"{_fact_atom}(?:(?: \|\| | - | ){_fact_atom}){{0,7}}\Z")
_fact_name=re.compile(r"(?:@[a-z0-9._-]+/)?[a-z0-9._-]+\Z")
_fact_engines=frozenset(("node","npm","pnpm","yarn","bun"))
_fact_platform=frozenset(("linux","darwin","win32","freebsd","openbsd","netbsd","sunos","aix","android","x64","arm64","arm","ia32","ppc64","s390x","riscv64","loong64","mips","mipsel","glibc","musl"))
_fact_libs=frozenset(("libc.so.6","libm.so.6","libdl.so.2","libpthread.so.0","librt.so.1","libgcc_s.so.1","libstdc++.so.6","ld-linux-x86-64.so.2"))
_fact_ext=(".sh",".bash",".zsh",".fish",".ksh",".cmd",".bat",".ps1",".vbs",".py",".pl",".rb")
_fact_keys=("gypfile","binary","config","os","cpu","libc")
_fact_states=("ACTUAL_ABSENCE_OBSERVED","MATCH","MISMATCH","UNPROJECTED_PRESENT")
def fact_range(v):return type(v)is str and 0<len(v)<=80 and _fact_range.fullmatch(v) is not None
def fact_value(k,v):
    if v is None:return True
    if k in ("os","cpu","libc"):
        return type(v)is list and 0<len(v)<=64 and all(type(x)is str and x.lstrip("!") in _fact_platform and x.count("!")<=1 for x in v) and len(set(v))==len(v)
    if type(v)is not dict or len(v)>64:return False
    for n,x in v.items():
        if type(n)is not str or not 1<=len(n)<=128:return False
        if k=="engines":
            if n not in _fact_engines:return False
        elif _fact_name.fullmatch(n)is None:return False
        if k=="peerDependenciesMeta":
            if type(x)is not dict or set(x)!={"optional"} or type(x["optional"])is not bool:return False
        elif not fact_range(x):return False
    return True
def fact_digest(v):return digest(v)
def safe_field(k,v):
    return [False,v,fact_digest(v)] if fact_value(k,v) else [True,None,fact_digest(v)]
def valid_field(k,v):
    return type(v)is list and len(v)==3 and type(v[0])is bool and h(v[2]) and (v[1] is None if v[0] else fact_value(k,v[1]) and v[2]==fact_digest(v[1]))
def leaf_flags(o):
    scripts=o.get("scripts",{});bins=o.get("bin",{})
    need(type(scripts)is dict and (type(bins)is str or type(bins)is dict),"REVIEW_FACTS_SHAPE")
    return (int(bool(scripts))|int(bool(bins))<<1|sum(1<<(i+2) for i,k in enumerate(_fact_keys) if k in o),
            sum(1<<i for i,k in enumerate(pkg.LIFECYCLE) if k in scripts),len(scripts),len(bins) if type(bins)is dict else 1)
def native_value(v,kind):
    ok=type(v)is str and (v in _fact_libs if kind=="lib" else re.fullmatch(r"(?:GLIBC|GLIBCXX|CXXABI|GCC)_[0-9]{1,4}(?:\.[0-9]{1,4}){0,3}",v)is not None)
    return [0,v] if ok else [1,fact_digest(v)]
def valid_native_value(v,kind):
    return type(v)is list and len(v)==2 and type(v[0])is int and (v==native_value(v[1],kind) if v[0]==0 else v[0]==1 and h(v[1]))
def fact_native(shape):
    need(shape["actual_abi"] is False and shape["authority"] is False,"REVIEW_FACTS_SHAPE")
    interp=shape["interp"];need(interp in (None,"/lib64/ld-linux-x86-64.so.2"),"REVIEW_FACTS_SHAPE")
    need(shape["role"] in ("EXECUTABLE","ADDON"),"REVIEW_FACTS_SHAPE")
    return [1 if shape["role"]=="EXECUTABLE" else 2,shape["sha256"],shape["bytes"],shape["elf_type"],0 if interp is None else 1,
            [native_value(x,"lib") for x in shape["needed"]],[[native_value(x,"lib"),native_value(y,"version")] for x,y in shape["version_needs"]],
            fact_digest([shape["dynamic_tags"],shape["dynamic_flag_values"]]),shape["stack_noexec"]]
def valid_fact_native(x):
    return type(x)is list and len(x)==9 and type(x[0])is int and x[0] in (1,2) and h(x[1]) and type(x[2])is int and 64<=x[2]<=32*1024*1024 and type(x[3])is int and x[3] in (2,3) and type(x[4])is int and x[4] in (0,1) and type(x[5])is list and len(x[5])<=64 and all(valid_native_value(y,"lib") for y in x[5]) and type(x[6])is list and len(x[6])<=256 and all(type(y)is list and len(y)==2 and valid_native_value(y[0],"lib") and valid_native_value(y[1],"version") for y in x[6]) and h(x[7]) and x[8] is True
def project_review_row(o,files,expected,prior):
    # All current facts derive from the exact recomputed R031 observation.
    i,oh,ah,counts,mask=prior
    need(fact_digest(o)==oh and o["receipt"]["archive_sha256"]==ah and tuple(o["file_class_counts"].get(k,0) for k in FACTS_CLASSES)==counts and sum(1<<FACTS_HOLDS.index(k) for k in set(o["holds"]))==mask,"REVIEW_FACTS_PRIOR")
    root=bytes(files["package.json"][0]);need(pkg.sha(root)==o["manifest_sha256"],"REVIEW_FACTS_PRIOR")
    obj=pkg.strict_json(root);dec=o["declaration"]
    states="".join(str(_fact_states.index(dec["fields"][k])) for k in pkg.FIELDS)
    details=[[j,safe_field(k,obj.get(k))] for j,k in enumerate(pkg.FIELDS) if states[j] in "23"]
    bins=[]
    for name,target in sorted(o["record"]["bin"].items()):
        need(target in files,"BIN_TARGET")
        body,ex=files[target];bins.append([fact_digest(name),fact_digest(target),len(body),m.sha(body),ex])
    top=[o["manifest_sha256"],dec["scripts_count"],dec["scripts_sha256"],sum(1<<j for j,k in enumerate(pkg.LIFECYCLE) if k in dec["known_lifecycle"]),
         obj.get("gypfile",False),obj.get("hasInstallScript",False),"binding.gyp" in files]
    declarations=[];direct=[]
    for leaf,(view,ex) in sorted(files.items()):
        body=bytes(view);kind=obs.elf.file_class(o["record"]["location"]+"/"+leaf,body,0o500 if ex else 0o400)
        if kind=="PACKAGE_DECLARATION_REVIEW_HOLD":
            if leaf=="package.json":declarations.append([0,*leaf_flags(obj)])
            else:
                try:nested=pkg.strict_json(body,262144)
                except pkg.Hold:declarations.append([2,fact_digest(leaf),m.sha(body)])
                else:
                    flags=leaf_flags(nested);declarations.append([1,fact_digest(leaf),m.sha(body),*flags,fact_digest(nested.get("scripts",{}))])
        if kind=="DIRECT_SCRIPT_OR_EXEC_MODE_REVIEW_HOLD":
            ext=next((j+1 for j,t in enumerate(_fact_ext) if leaf.lower().endswith(t)),0)
            direct.append([fact_digest(leaf),m.sha(body),len(body),ex,body.startswith((b"#!",b"\xef\xbb\xbf#!")),ext,leaf in o["record"]["bin"].values()])
    native=[fact_native(shape) for _,shape in sorted(o["native_shapes"].items())]
    return [i,states,details,bins,top,declarations,direct,native]

def valid_leaf_flags(x):
    return type(x)is list and len(x)==4 and all(type(v)is int for v in x) and 0<x[0]<256 and 0<=x[1]<1<<len(pkg.LIFECYCLE) and 0<=x[2]<=100000 and 0<=x[3]<=100000
def valid_decl(x):
    if type(x)is not list or not x or type(x[0])is not int:return False
    if x[0]==0:return len(x)==5 and valid_leaf_flags(x[1:])
    if x[0]==1:return len(x)==8 and h(x[1]) and h(x[2]) and valid_leaf_flags(x[3:7]) and h(x[7])
    return x[0]==2 and len(x)==3 and h(x[1]) and h(x[2])
def valid_review_row(r,prior):
    i,oh,ah,counts,mask=prior
    if type(r)is not list or len(r)!=8 or type(r[0])is not int or r[0]!=i:return False
    states,details,bins,top,decl,direct,native=r[1:]
    if type(states)is not str or len(states)!=len(pkg.FIELDS) or re.fullmatch(r"[0-3]+",states)is None:return False
    if ("2" in states)!=bool(mask&(1<<FACTS_HOLDS.index("DECLARATION_DRIFT"))) or ("3" in states)!=bool(mask&(1<<FACTS_HOLDS.index("UNPROJECTED_METADATA"))):return False
    indices=[j for j in range(len(states)) if states[j] in "23"]
    if type(details)is not list or len(details)!=len(indices):return False
    for j,row in zip(indices,details):
        if type(row)is not list or len(row)!=2 or type(row[0])is not int or row[0]!=j or not valid_field(pkg.FIELDS[j],row[1]):return False
    if type(bins)is not list or len(bins)>32 or not all(type(x)is list and len(x)==5 and h(x[0]) and h(x[1]) and type(x[2])is int and 0<=x[2]<=32*1024*1024 and h(x[3]) and type(x[4])is bool for x in bins):return False
    if bool(mask&(1<<FACTS_HOLDS.index("BIN_UNPROJECTED_REVIEW"))) and not bins:return False
    if type(top)is not list or len(top)!=7 or not h(top[0]) or type(top[1])is not int or not 0<=top[1]<=256 or not h(top[2]) or type(top[3])is not int or not 0<=top[3]<1<<len(pkg.LIFECYCLE) or any(type(x)is not bool for x in top[4:]):return False
    if type(decl)is not list or len(decl)!=counts[FACTS_CLASSES.index("PACKAGE_DECLARATION_REVIEW_HOLD")] or not all(valid_decl(x) for x in decl):return False
    if sum(x[0]==0 for x in decl)>1:return False
    if type(direct)is not list or len(direct)!=counts[FACTS_CLASSES.index("DIRECT_SCRIPT_OR_EXEC_MODE_REVIEW_HOLD")] or not all(type(x)is list and len(x)==7 and h(x[0]) and h(x[1]) and type(x[2])is int and 0<=x[2]<=32*1024*1024 and type(x[3])is bool and type(x[4])is bool and type(x[5])is int and 0<=x[5]<=len(_fact_ext) and type(x[6])is bool and (x[3] or x[4] or x[5]) for x in direct):return False
    if type(native)is not list or len(native)!=counts[FACTS_CLASSES.index("EXPECTED_NATIVE")] or not all(valid_fact_native(x) for x in native):return False
    if native and (i not in (22,33) or len(native)!=1 or native[0][0]!=(1 if i==22 else 2)):return False
    return True
def valid_review_facts(q,complete_code):
    if type(q)is not dict or set(q)!={"prior_run","prior_job","prior_terminal_sha256","prior_batch_sha256","prior_rows_sha256","rows","active_placement","complete","authority"} or type(q["prior_run"])is not int or q["prior_run"]!=FACTS_PRIOR_RUN or type(q["prior_job"])is not int or q["prior_job"]!=FACTS_PRIOR_JOB or q["prior_terminal_sha256"]!=FACTS_PRIOR_TERMINAL or q["prior_batch_sha256"]!=FACTS_PRIOR_BATCH or q["prior_rows_sha256"]!=FACTS_ROWS_SHA or q["authority"] is not False or type(q["complete"])is not bool:return False
    rows=q["rows"];active=q["active_placement"]
    if type(rows)is not list or len(rows)>len(FACTS_ROWS) or not all(valid_review_row(r,p) for r,p in zip(rows,FACTS_ROWS)):return False
    if active is not None and (type(active)is not int or len(rows)>=len(FACTS_ROWS) or active!=FACTS_ROWS[len(rows)][0]):return False
    if q["complete"] is not complete_code or q["complete"] and (active is not None or len(rows)!=len(FACTS_ROWS)):return False
    return len(a.canonical(q))<=FACTS_CAP
def review_facts(scope_raw,fetch_raw,transport,read,guard):
    global FACTS_RESULT
    facts={"prior_run":FACTS_PRIOR_RUN,"prior_job":FACTS_PRIOR_JOB,"prior_terminal_sha256":FACTS_PRIOR_TERMINAL,"prior_batch_sha256":FACTS_PRIOR_BATCH,"prior_rows_sha256":FACTS_ROWS_SHA,"rows":[],"active_placement":None,"complete":False,"authority":False}
    FACTS_RESULT=facts
    targets,paths=scope_plan(scope_raw,fetch_raw,fictional=False)
    need(type(transport)is dict and set(transport)=={"rows","transport_sha256","custody_sha256","fixture_only","authority"} and h(transport["transport_sha256"]) and h(transport["custody_sha256"]) and transport["fixture_only"] is False and transport["authority"] is False,"TRANSPORT")
    rows=transport["rows"];need(type(rows)is tuple and len(rows)==len(targets)==223,"TRANSPORT_ROWS")
    lim=m.Limits();cap=m.BatchLimits();total=0;physical=0;count=0;spelling={};seen=set();chars=0
    by={}
    for target,row in zip(targets,rows):
        guard();need(type(row)is tuple and len(row)==7 and type(row[0])is int and row[:5]==target and type(row[5])is int and 18<=row[5]<=lim.compressed and h(row[6]),"TRANSPORT_ROW")
        by[row[1:3]]=row;total+=row[5];need(total<=cap.unique_compressed,"COMPRESSED_CAP")
    locset={p.lower():p for p,_,_ in paths};need(len(locset)==len(paths),"LOCATION_ALIAS")
    need(len(paths)==225 and len(FACTS_ROWS)==187 and len({(paths[r[0]][1],paths[r[0]][2]) for r in FACTS_ROWS})==185,"REVIEW_FACTS_PRIOR")
    for prior in FACTS_ROWS:
        guard();i=prior[0];facts["active_placement"]=i
        p,n,v=paths[i];pin=by[(n,v)]
        parts,names=m.location(p);need(names[-1]==n,"LOCATION_IDENTITY")
        for j in range(1,len(parts)):
            if parts[j]=="node_modules":
                path="/".join(parts[:j]);need(locset.get(path.lower())==path,"MISSING_PARENT")
        raw=read(pin[0]);guard();need(type(raw)is bytes and len(raw)==pin[5] and pkg.sha(raw)==pin[6]==prior[2],"HELD_ARCHIVE_PIN")
        o=obs._observe(raw,scope_raw,p,False);guard()
        # Recompute exact prior observation before deriving any public facts.
        need(fact_digest(o)==prior[1],"REVIEW_FACTS_PRIOR")
        record=o["record"];receipt=o["receipt"];expected=pkg.scope_entry(scope_raw,p)
        files,e=m.tar_selected_inspection(raw,lim,p,n,v,pin[3],pin[4]);guard()
        need(e==o["source_exception_evidence"] and tuple((k,len(b),m.sha(b),ex) for k,(b,ex) in sorted(files.items()))==receipt["files"],"REVIEW_FACTS_PRIOR")
        omitted=m.validate_inspection_evidence(record,receipt,e)
        for leaf,size,hs,ex in (*receipt["files"],*omitted):
            guard();physical+=size;count+=1;need(physical<=cap.physical and count<=cap.files,"PHYSICAL_CAP")
            path=p+"/"+leaf;key=path.lower();need(key not in seen,"FILE_COLLISION");seen.add(key)
            xs=path.split("/")
            for j in range(1,len(xs)+1):
                t="/".join(xs[:j]);key=t.lower()
                if key not in spelling:
                    spelling[key]=t;chars+=len(t);need(len(spelling)<=cap.path_nodes and chars<=cap.path_chars,"PATH_CAP")
                else:need(spelling[key]==t,"CASE_COLLISION")
        r=project_review_row(o,files,expected,prior);need(valid_review_row(r,prior),"REVIEW_FACTS_SHAPE")
        del raw,files,o;guard()
        trial={**facts,"rows":[*facts["rows"],r],"active_placement":None};need(len(a.canonical(trial))<=FACTS_CAP,"REVIEW_FACTS_CAP")
        facts["rows"].append(r);facts["active_placement"]=None;guard()
    for key in seen:
        guard();xs=key.split("/");need(not any("/".join(xs[:j]) in seen for j in range(1,len(xs))),"FILE_PARENT_ALIAS")
    guard();facts["complete"]=True;need(valid_review_facts(facts,True),"REVIEW_FACTS_SHAPE")
    return facts

def _batch(scope_raw,fetch_raw,transport,read,*,fictional):
    """Private pure candidate seam; future real adapter unbound. read(ordinal)
    must supply one immutable held byte object, never a network callback."""
    global BATCH_OCTAL_HOLD,BATCH_NATIVE_HOLD,BATCH_TEXT_HOLD,BATCH_PREFIX_HOLD
    BATCH_OCTAL_HOLD=None;BATCH_NATIVE_HOLD=None;BATCH_TEXT_HOLD=None;BATCH_PREFIX_HOLD=None
    targets,paths=scope_plan(scope_raw,fetch_raw,fictional=fictional)
    need(type(transport)is dict and set(transport)=={"rows","transport_sha256","custody_sha256","fixture_only","authority"},"TRANSPORT")
    need(h(transport["transport_sha256"]) and h(transport["custody_sha256"]) and transport["fixture_only"] is fictional and transport["authority"] is False,"TRANSPORT")
    rows=transport["rows"];need(type(rows)is tuple and len(rows)==len(targets),"TRANSPORT_ROWS")
    pins={};compressed=0;lim=m.Limits();cap=m.BatchLimits()
    for target,row in zip(targets,rows):
        need(type(row)is tuple and len(row)==7 and type(row[0])is int and row[:5]==target and type(row[5])is int and 18<=row[5]<=lim.compressed and h(row[6]),"TRANSPORT_ROW")
        compressed+=row[5];need(compressed<=cap.unique_compressed,"COMPRESSED_CAP")
        pins[row[1:3]]=row
    observations=[];physical=0;file_count=0;chars=0;receipt_bytes=4096;seen={};spelling={};dups={};class_counts={};review=set();hold_count=0
    locset={p.lower():p for p,_,_ in paths}
    need(len(locset)==len(paths),"LOCATION_ALIAS")
    for p,n,v in paths:
        parts,names=m.location(p);need(names[-1]==n,"LOCATION_IDENTITY")
        for i in range(1,len(parts)):
            if parts[i]=="node_modules":
                ancestor="/".join(parts[:i]);need(locset.get(ancestor.lower())==ancestor,"MISSING_PARENT")
        pin=pins[(n,v)]
        raw=read(pin[0]);need(type(raw)is bytes and len(raw)==pin[5] and pkg.sha(raw)==pin[6],"HELD_ARCHIVE_PIN")
        try:o=obs._observe(raw,scope_raw,p,fictional)
        except m.Hold as exc:
            if exc.args==("OCTAL",) and type(getattr(exc,"octal_failure",None)) is dict:
                BATCH_OCTAL_HOLD={"ordinal":pin[0],**exc.octal_failure}
            if exc.args in (("TEXT_PADDING",),("TEXT_FIELD",)) and type(getattr(exc,"text_failure",None)) is dict:
                BATCH_TEXT_HOLD={"ordinal":pin[0],**exc.text_failure}
            if exc.args==("PACKAGE_PREFIX",) and type(getattr(exc,"prefix_failure",None)) is dict:
                BATCH_PREFIX_HOLD={"ordinal":pin[0],**exc.prefix_failure}
            raise
        except obs.elf.Hold as exc:
            if type(getattr(exc,"native_failure",None))is dict:
                BATCH_NATIVE_HOLD={"ordinal":pin[0],**exc.native_failure}
            raise
        del raw
        r=o["record"];z=o["receipt"]
        need((r["name"],r["version"],r["resolved"],r["integrity"],r["compressed_bytes"],z["archive_sha256"])==pin[1:],"RECORD_PIN")
        # Repeated coordinates must have identical complete record and receipt
        # content except the explicitly modeled physical location.
        k=(n,v);same=digest([{k:v for k,v in x.items() if k!="location"} for x in (r,z)]+[o["source_exception_evidence"]])
        need(k not in dups or dups[k]==same,"DUPLICATE_ARCHIVE_DRIFT");dups[k]=same
        m.validate_receipt_shape(z,lim)
        omitted=m.validate_inspection_evidence(r,z,o["source_exception_evidence"])
        need(len(z["files"])+len(omitted)<=lim.members,"MEMBER_CAP")
        for leaf,size,sha,orig_exec in (*z["files"],*omitted):
            physical+=size;file_count+=1;need(physical<=cap.physical and file_count<=cap.files,"PHYSICAL_CAP")
            path=p+"/"+leaf;key=path.lower()
            need(key not in seen,"FILE_COLLISION");seen[key]=path
            x=path.split("/")
            for j in range(1,len(x)+1):
                q="/".join(x[:j]);key=q.lower()
                if key not in spelling:
                    spelling[key]=q;chars+=len(q);need(len(spelling)<=cap.path_nodes and chars<=cap.path_chars,"PATH_CAP")
                else:need(spelling[key]==q,"CASE_COLLISION")
        for kind,count in o["file_class_counts"].items():class_counts[kind]=class_counts.get(kind,0)+count
        review.update(o["file_class_review_required"])
        hold_count+=bool(o["holds"] or o["file_class_review_required"])
        receipt_bytes+=len(a.canonical(o))+1;need(receipt_bytes<=cap.receipt_chars,"RECEIPT_CAP")
        observations.append(o)
    for key in seen:
        x=key.split("/");need(not any("/".join(x[:j]) in seen for j in range(1,len(x))),"FILE_PARENT_ALIAS")
    need(len(dups)==len(targets) and sum(class_counts.values())==file_count,"CLOSURE_COUNTS")
    return {"schema":"BATCH_INSPECTION_R002","fixture_only":fictional,"scope_sha256":pkg.sha(scope_raw),
            "fetch_scope_sha256":None if fictional else FETCH_SHA,
            "transport_sha256":transport["transport_sha256"],"custody_sha256":transport["custody_sha256"],
            "transport_rows_sha256":digest(rows),"observations":tuple(observations),
            "unique_archives":len(targets),"physical_locations":len(paths),"unique_compressed_bytes":compressed,
            "physical_bytes":physical,"files":file_count,"path_nodes":len(spelling),"path_chars":chars,
            "receipt_projection_bytes":receipt_bytes,"class_counts":class_counts,"classes_requiring_review":sorted(review),
            "class_dispositions":{k:obs.CLASS_DISPOSITIONS[k] for k in class_counts},
            "locations_with_review_holds":hold_count,"status":"OBSERVED_NOT_ACCEPTED_HOLD",
            "independent_review_verified":False,"custody_verified":False,"optional_qualified":False,
            "placement_qualified":False,"abi_qualified":False,"materialized":False,"authority":False}

def inspect_batch(scope_raw,transport,read,*,fictional=False):
    need(fictional is True,"ACTUAL_BATCH_UNBOUND")
    return _batch(scope_raw,None,transport,read,fictional=True)

def compare_fixture_observers(first,second,first_terminal,second_terminal):
    """Compare two already-produced fictional observations, no origin/auth proof."""
    need(type(first)is dict and type(second)is dict and first is not second,"DISTINCT_FIXTURE")
    need(first.get("schema")==second.get("schema")=="BATCH_INSPECTION_R002" and
         first.get("status")==second.get("status")=="OBSERVED_NOT_ACCEPTED_HOLD" and
         type(first.get("observations")) is tuple and type(second.get("observations")) is tuple and
         first.get("fixture_only") is True and second.get("fixture_only") is True and
         first.get("authority") is False and second.get("authority") is False,"FIXTURE")
    need(h(first_terminal) and h(second_terminal) and first_terminal!=second_terminal,"FIXTURE_TERMINALS")
    need(digest(first)==digest(second),"OBSERVATION_MISMATCH")
    return {"status":"FIXTURE_COMPARISON_ONLY_HOLD","batch_sha256":digest(first),
            "terminal_hashes":(first_terminal,second_terminal),"independent_review_verified":False,"authority":False}

def actual_admission(*args,**kwargs):raise Hold("ACTUAL_INDEPENDENT_BATCH_REVIEW_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
